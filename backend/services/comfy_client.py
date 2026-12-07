from __future__ import annotations

import asyncio
import io
import json
import re
import textwrap
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from backend.core.config import AppConfig
from backend.core.gpu_lock import SingleGPULock
from backend.db.database import Database
from backend.db.models import GeneratedImageItem, GenerationCreate, GenerationJobOut
from backend.services.dataset_service import sanitize_filename
from backend.services.lora_sync import LoRASyncService

PLACEHOLDER_PATTERN = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def substitute_placeholders(obj: Any, values: Dict[str, Any]) -> Any:
    """Safely substitute {{KEY}} placeholders inside a parsed JSON tree.

    If a string value is an exact placeholder like '{{SEED}}', it is replaced
    with the typed value (int/float/str). If embedded inside a longer string,
    it is interpolated as a string without breaking JSON encoding.
    """
    if isinstance(obj, dict):
        return {k: substitute_placeholders(v, values) for k, v in obj.items()}
    if isinstance(obj, list):
        return [substitute_placeholders(item, values) for item in obj]
    if isinstance(obj, str):
        exact = re.fullmatch(r"\{\{([A-Z0-9_]+)\}\}", obj)
        if exact and exact.group(1) in values:
            return values[exact.group(1)]

        def _repl(match: re.Match) -> str:
            key = match.group(1)
            return str(values[key]) if key in values else match.group(0)

        return PLACEHOLDER_PATTERN.sub(_repl, obj)
    return obj


def extract_placeholders(obj: Any) -> List[str]:
    found: set = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, str):
            for m in PLACEHOLDER_PATTERN.findall(node):
                found.add(m)

    _walk(obj)
    return sorted(found)


class ComfyUIClient:
    def __init__(
        self,
        cfg: AppConfig,
        db: Database,
        gpu_lock: SingleGPULock,
        lora_sync: LoRASyncService,
        workflows_dir: Optional[Path] = None,
        data_dir: Optional[Path] = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.gpu_lock = gpu_lock
        self.lora_sync = lora_sync
        self.generation_progress: Optional[Dict[str, Any]] = None
        self.workflows_dir = Path(workflows_dir or cfg.resolve_path(cfg.storage.workflows_dir))
        self.workflows_dir.mkdir(parents=True, exist_ok=True)
        base_data = Path(data_dir or cfg.resolve_path(cfg.storage.data_dir))
        self.outputs_dir = base_data / "outputs"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.inputs_dir = base_data / "inputs"
        self.inputs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def base_url(self) -> str:
        return self.cfg.comfyui.base_url.rstrip("/")

    async def check_health(self) -> Dict[str, Any]:
        if self.cfg.comfyui.mock_mode:
            return {"reachable": True, "mock_mode": True, "base_url": self.base_url}
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{self.base_url}/system_stats")
                return {
                    "reachable": r.status_code == 200,
                    "mock_mode": False,
                    "base_url": self.base_url,
                }
        except Exception:
            return {"reachable": False, "mock_mode": False, "base_url": self.base_url}

    async def get_queue(self) -> Optional[Dict[str, Any]]:
        if self.cfg.comfyui.mock_mode:
            return {"queue_running": [], "queue_pending": []}
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{self.base_url}/queue")
                r.raise_for_status()
                return r.json()
        except Exception:
            return None

    async def free_memory(self) -> bool:
        if self.cfg.comfyui.mock_mode:
            return True
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.post(
                    f"{self.base_url}/free",
                    json={"unload_models": True, "free_memory": True},
                )
                return r.status_code == 200
        except Exception:
            return False

    @staticmethod
    def parse_object_info(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Extract installed models, samplers, and node summary from ComfyUI /object_info."""
        def _choices(node_name: str, field_name: str) -> List[str]:
            node = raw.get(node_name) or {}
            req = (node.get("input") or {}).get("required") or {}
            field = req.get(field_name)
            if isinstance(field, list) and field and isinstance(field[0], list):
                return [str(x) for x in field[0]]
            return []

        clips = sorted(set(_choices("CLIPLoader", "clip_name") + _choices("DualCLIPLoader", "clip_name1")))
        return {
            "checkpoints": _choices("CheckpointLoaderSimple", "ckpt_name"),
            "unets": _choices("UNETLoader", "unet_name"),
            "loras": _choices("LoraLoader", "lora_name"),
            "vaes": _choices("VAELoader", "vae_name"),
            "clips": clips,
            "samplers": _choices("KSampler", "sampler_name"),
            "node_count": len(raw),
            "node_names": sorted(raw.keys()),
        }

    async def inspect_environment(self) -> Dict[str, Any]:
        """Fetch ComfyUI /object_info (or mock summary) and persist a snapshot for inspection."""
        snapshot_path = self.outputs_dir.parent / "comfyui_env_snapshot.json"
        if self.cfg.comfyui.mock_mode:
            summary: Dict[str, Any] = {
                "reachable": True,
                "mock_mode": True,
                "base_url": self.base_url,
                "checkpoints": ["sd_xl_base_1.0.safetensors (mock)"],
                "unets": ["flux1-dev-fp8.safetensors (mock)"],
                "loras": [l.filename for l in self.lora_sync.list_loras()],
                "vaes": ["ae.safetensors (mock)"],
                "clips": ["t5xxl_fp8_e4m3fn.safetensors (mock)", "clip_l.safetensors (mock)"],
                "samplers": ["euler", "dpmpp_2m", "dpmpp_2m_sde"],
                "node_count": 42,
                "snapshot_path": str(snapshot_path),
            }
            snapshot_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            return summary

        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{self.base_url}/object_info")
            r.raise_for_status()
            parsed = self.parse_object_info(r.json())

        summary = {
            "reachable": True,
            "mock_mode": False,
            "base_url": self.base_url,
            "snapshot_path": str(snapshot_path),
            **parsed,
        }
        snapshot_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    def list_templates(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for p in sorted(self.workflows_dir.glob("*.json")):
            try:
                parsed = json.loads(p.read_text(encoding="utf-8"))
                placeholders = extract_placeholders(parsed)
            except Exception:
                placeholders = []
            items.append({"name": p.name, "placeholders": placeholders})
        return items

    def save_template(self, filename: str, raw_content: bytes) -> Dict[str, Any]:
        safe_name = sanitize_filename(filename)
        if not safe_name.lower().endswith(".json"):
            raise ValueError("Workflow template must be a .json file")
        try:
            parsed = json.loads(raw_content.decode("utf-8"))
        except Exception as e:
            raise ValueError(f"Invalid JSON workflow template: {e}")
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError("Workflow template must be a non-empty JSON object")

        dest = self.workflows_dir / safe_name
        dest.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"name": safe_name, "placeholders": extract_placeholders(parsed)}

    def render_workflow(self, template_name: str, values: Dict[str, Any]) -> Dict[str, Any]:
        safe_name = sanitize_filename(template_name)
        tpl_path = self.workflows_dir / safe_name
        if not tpl_path.exists():
            raise FileNotFoundError(f"Workflow template not found: {safe_name}")
        parsed = json.loads(tpl_path.read_text(encoding="utf-8"))
        return substitute_placeholders(parsed, values)

    def get_template_placeholders(self, template_name: str) -> List[str]:
        safe_name = sanitize_filename(template_name)
        tpl_path = self.workflows_dir / safe_name
        if not tpl_path.exists():
            raise FileNotFoundError(f"Workflow template not found: {safe_name}")
        parsed = json.loads(tpl_path.read_text(encoding="utf-8"))
        return extract_placeholders(parsed)

    async def upload_input_image(self, filename: str, content: bytes) -> Dict[str, Any]:
        """Save reference/pose image locally and push to ComfyUI /upload/image when live."""
        safe_name = sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError(f"Unsupported image extension: {ext}")

        stored_name = f"ref_{uuid.uuid4().hex[:8]}_{safe_name}"
        local_path = self.inputs_dir / stored_name
        local_path.write_bytes(content)

        comfy_name = stored_name
        if not self.cfg.comfyui.mock_mode:
            async with httpx.AsyncClient(timeout=30.0) as client:
                files = {"image": (stored_name, content, f"image/{ext.lstrip('.')}")}
                r = await client.post(
                    f"{self.base_url}/upload/image",
                    files=files,
                    data={"overwrite": "true"},
                )
                r.raise_for_status()
                comfy_name = r.json().get("name", stored_name)

        return {
            "filename": comfy_name,
            "local_url": f"/media/inputs/{stored_name}",
            "uploaded_to_comfyui": not self.cfg.comfyui.mock_mode,
        }

    def _render_mock_png(
        self,
        out_path: Path,
        prompt: str,
        lora_name: str,
        strength: float,
        seed: int,
        template_name: str,
        extra_info: Optional[List[str]] = None,
    ) -> None:
        # Color shifts subtly with LoRA strength so strength sweeps are visually distinct
        accent_r = min(230, max(35, int(60 + strength * 120)))
        accent_g = min(210, max(45, int(110 + (1.0 - min(strength, 1.0)) * 70)))
        accent_b = 175
        img = Image.new("RGB", (512, 512), color=(24, 26, 36))
        draw = ImageDraw.Draw(img)
        draw.rectangle([16, 16, 496, 496], outline=(accent_r, accent_g, accent_b), width=4)
        draw.rectangle([28, 28, 484, 118], fill=(accent_r, accent_g, accent_b))
        draw.text((44, 44), "ComfyUI + LoRA Studio (MOCK PREVIEW)", fill=(255, 255, 255))
        draw.text((44, 74), f"Template: {template_name}", fill=(240, 244, 255))

        lines = [
            f"LoRA 1: {lora_name or 'None'} ({strength:.2f}) | Seed: {seed}",
            *(extra_info or []),
            "",
            "Prompt:",
            *textwrap.wrap(prompt, width=48)[:7],
        ]
        y = 140
        for line in lines:
            draw.text((40, y), line, fill=(225, 232, 245))
            y += 26
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, format="PNG")

    async def _run_live_comfy(self, workflow: Dict[str, Any], job_dir: Path, suffix: str) -> tuple:
        client_id = uuid.uuid4().hex
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(
                f"{self.base_url}/prompt",
                json={"prompt": workflow, "client_id": client_id},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"ComfyUI rejected workflow (HTTP {resp.status_code}): {resp.text[:600]}")
            prompt_id = resp.json()["prompt_id"]

            # Poll /history/{prompt_id} until outputs appear
            for _ in range(360):
                hist_resp = await client.get(f"{self.base_url}/history/{prompt_id}")
                hist_resp.raise_for_status()
                hist = hist_resp.json()
                if prompt_id in hist:
                    outputs = hist[prompt_id].get("outputs", {})
                    saved_files: List[str] = []
                    for node_out in outputs.values():
                        for idx, img_meta in enumerate(node_out.get("images", [])):
                            params = {
                                "filename": img_meta["filename"],
                                "subfolder": img_meta.get("subfolder", ""),
                                "type": img_meta.get("type", "output"),
                            }
                            view_resp = await client.get(f"{self.base_url}/view", params=params)
                            view_resp.raise_for_status()
                            local_name = f"{suffix}_{idx}_{img_meta['filename']}"
                            (job_dir / local_name).write_bytes(view_resp.content)
                            saved_files.append(local_name)
                    return prompt_id, saved_files
                await asyncio.sleep(0.5)
        raise TimeoutError("Timed out waiting for ComfyUI generation result")

    def _row_to_out(self, row: Dict[str, Any]) -> GenerationJobOut:
        imgs = [GeneratedImageItem(**i) for i in json.loads(row.get("output_images_json") or "[]")]
        return GenerationJobOut(
            id=row["id"],
            lora_id=row["lora_id"],
            template_name=row["template_name"],
            prompt=row["prompt"],
            negative_prompt=row["negative_prompt"],
            lora_strength=row["lora_strength"],
            seed=row["seed"],
            steps=row["steps"],
            status=row["status"],
            output_images=imgs,
            comfy_prompt_id=row["comfy_prompt_id"],
            error_message=row["error_message"],
            created_at=row["created_at"],
        )

    def list_jobs(self) -> List[GenerationJobOut]:
        rows = self.db.fetchall("SELECT * FROM generation_jobs ORDER BY created_at DESC LIMIT 50")
        return [self._row_to_out(r) for r in rows]

    def delete_job(self, job_id: str) -> None:
        row = self.db.fetchone("SELECT status FROM generation_jobs WHERE id = ?", (job_id,))
        if row is None:
            raise KeyError(job_id)
        if row["status"] == "running":
            raise ValueError("生成中，完成后才能删除。")
        self.db.execute("DELETE FROM generation_jobs WHERE id = ?", (job_id,))

    async def _prepare_crop_and_stitch(
        self, input_name: str, mask_name: str
    ) -> Optional[Tuple[str, str, Image.Image, Image.Image, Tuple[int, int, int, int]]]:
        """Crop around the painted mask bbox with generous context and upscale to 1024px."""
        input_path = self.inputs_dir / input_name
        mask_path = self.inputs_dir / mask_name
        if not input_path.exists() or not mask_path.exists():
            return None

        orig_img = ImageOps.exif_transpose(Image.open(input_path)).convert("RGB")
        w, h = orig_img.size
        mask_img = Image.open(mask_path).convert("L")
        if mask_img.size != (w, h):
            mask_img = mask_img.resize((w, h), Image.Resampling.BILINEAR)

        bbox = mask_img.point(lambda p: 255 if p > 12 else 0).getbbox()
        if not bbox:
            return None

        bx0, by0, bx1, by1 = bbox
        bw, bh = bx1 - bx0, by1 - by0
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        # Generous context window (~2.2x mask span) so hair, neck, shoulders & lighting match seamlessly
        side = max(bw, bh) * 2.2
        side = max(side, min(w, h, 256))
        side = min(side, max(w, h))

        x0 = max(0, int(round(cx - side / 2.0)))
        y0 = max(0, int(round(cy - side / 2.0)))
        x1 = min(w, int(round(cx + side / 2.0)))
        y1 = min(h, int(round(cy + side / 2.0)))
        # Keep box valid
        if (x1 - x0) < 32 or (y1 - y0) < 32:
            return None

        crop_box = (x0, y0, x1, y1)
        crop_img = orig_img.crop(crop_box)
        crop_mask = mask_img.crop(crop_box)

        cw, ch = crop_img.size
        target_long = 1024
        scale = target_long / float(max(cw, ch))
        up_w = max(64, int(round(cw * scale / 16.0)) * 16)
        up_h = max(64, int(round(ch * scale / 16.0)) * 16)

        up_img = crop_img.resize((up_w, up_h), Image.Resampling.LANCZOS)
        # Keep the face interior 100% solid white (255) and only feather a thin outer rim on the 1024px crop
        up_mask_raw = crop_mask.resize((up_w, up_h), Image.Resampling.BILINEAR)
        up_mask_bin = up_mask_raw.point(lambda p: 255 if p > 32 else 0)
        up_mask = up_mask_bin.filter(ImageFilter.GaussianBlur(radius=12))

        img_buf = io.BytesIO()
        up_img.save(img_buf, format="PNG")
        mask_buf = io.BytesIO()
        up_mask.convert("RGB").save(mask_buf, format="PNG")

        up_img_res = await self.upload_input_image("crop_input.png", img_buf.getvalue())
        up_mask_res = await self.upload_input_image("crop_mask.png", mask_buf.getvalue())
        return up_img_res["filename"], up_mask_res["filename"], orig_img, mask_img, crop_box

    def _stitch_refined_patch(
        self,
        output_path: Path,
        orig_img: Image.Image,
        mask_img: Image.Image,
        crop_box: Tuple[int, int, int, int],
    ) -> None:
        """Downscale refined high-res patch and feather-blend it back onto the original full image."""
        x0, y0, x1, y1 = crop_box
        cw, ch = x1 - x0, y1 - y0
        refined = Image.open(output_path).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
        alpha = mask_img.crop(crop_box)
        feather_r = max(3, min(cw, ch) // 36)
        soft_alpha = alpha.filter(ImageFilter.GaussianBlur(radius=feather_r))

        stitched = orig_img.copy()
        base_region = stitched.crop(crop_box)
        blended = Image.composite(refined, base_region, soft_alpha)
        stitched.paste(blended, (x0, y0))
        stitched.save(output_path, format="PNG")

    def _resolve_lora_name(self, lora_id: Optional[str], fallback_name: Optional[str] = None) -> str:
        if lora_id:
            lora = self.lora_sync.get_lora(lora_id)
            if not lora:
                raise KeyError(f"LoRA not found: {lora_id}")
            return lora.filename
        return (fallback_name or "").strip()

    async def generate(self, payload: GenerationCreate) -> GenerationJobOut:
        lora_filename = self._resolve_lora_name(payload.lora_id)
        lora_2_filename = self._resolve_lora_name(payload.lora_2_id, payload.lora_2_name)
        lora_3_filename = self._resolve_lora_name(payload.lora_3_id, payload.lora_3_name)

        placeholders = self.get_template_placeholders(payload.template_name)
        input_img = sanitize_filename(payload.input_image) if payload.input_image else ""
        mask_img = sanitize_filename(payload.mask_image) if payload.mask_image else ""
        pose_img = sanitize_filename(payload.pose_image) if payload.pose_image else input_img
        if "INPUT_IMAGE" in placeholders and not input_img:
            raise ValueError(
                f"Workflow template '{payload.template_name}' requires an input_image (upload a reference image first)."
            )
        if "MASK_IMAGE" in placeholders and not mask_img:
            raise ValueError(
                f"Workflow template '{payload.template_name}' requires a mask_image (paint the region to edit first)."
            )

        effective_input_img = input_img
        effective_mask_img = mask_img
        stitch_ctx: Optional[Tuple[Image.Image, Image.Image, Tuple[int, int, int, int]]] = None
        if payload.crop_and_stitch and "INPUT_IMAGE" in placeholders and "MASK_IMAGE" in placeholders:
            prep = await self._prepare_crop_and_stitch(input_img, mask_img)
            if prep is not None:
                effective_input_img, effective_mask_img, orig_im, mask_im, crop_box = prep
                stitch_ctx = (orig_im, mask_im, crop_box)

        strengths = payload.strength_sweep if payload.strength_sweep else [payload.lora_strength]

        def _build_values(primary_strength: float) -> Dict[str, Any]:
            return {
                "PROMPT": payload.prompt,
                "NEGATIVE_PROMPT": payload.negative_prompt,
                "LORA_NAME": lora_filename,
                "LORA_STRENGTH": float(primary_strength),
                "LORA_2_NAME": lora_2_filename or lora_filename,
                "LORA_2_STRENGTH": float(payload.lora_2_strength if lora_2_filename else 0.0),
                "LORA_3_NAME": lora_3_filename or lora_filename,
                "LORA_3_STRENGTH": float(payload.lora_3_strength if lora_3_filename else 0.0),
                "INPUT_IMAGE": effective_input_img,
                "MASK_IMAGE": effective_mask_img,
                "POSE_IMAGE": pose_img,
                "DENOISE": float(payload.denoise),
                "CONTROLNET_STRENGTH": float(payload.controlnet_strength),
                "SEED": int(payload.seed),
                "STEPS": int(payload.steps),
            }

        # Validate template upfront before acquiring GPU lock
        self.render_workflow(payload.template_name, _build_values(strengths[0]))

        job_id = f"gen_{uuid.uuid4().hex[:10]}"
        await self.gpu_lock.acquire("generating", job_id)
        now = datetime.now(timezone.utc).isoformat()
        job_dir = (self.outputs_dir / job_id).resolve()
        job_dir.mkdir(parents=True, exist_ok=True)

        self.db.execute(
            """
            INSERT INTO generation_jobs (
                id, lora_id, template_name, prompt, negative_prompt,
                lora_strength, seed, steps, status, output_images_json,
                comfy_prompt_id, error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                payload.lora_id,
                payload.template_name,
                payload.prompt,
                payload.negative_prompt,
                strengths[0],
                payload.seed,
                payload.steps,
                "running",
                "[]",
                "",
                "",
                now,
            ),
        )

        try:
            images_out: List[Dict[str, Any]] = []
            self.generation_progress = {"job_id": job_id, "completed": 0, "total": len(strengths), "images": 0}
            last_prompt_id = ""
            extra_mock_lines: List[str] = []
            if lora_2_filename:
                extra_mock_lines.append(f"LoRA 2: {lora_2_filename} ({payload.lora_2_strength:.2f})")
            if lora_3_filename:
                extra_mock_lines.append(f"LoRA 3: {lora_3_filename} ({payload.lora_3_strength:.2f})")
            if input_img:
                extra_mock_lines.append(
                    f"Img2Img: {input_img[:24]} | Denoise: {payload.denoise:.2f} | PoseCN: {payload.controlnet_strength:.2f}"
                )

            for idx, strength in enumerate(strengths):
                rendered = self.render_workflow(payload.template_name, _build_values(float(strength)))
                if self.cfg.comfyui.mock_mode:
                    fname = f"s{idx}_{strength:.2f}.png"
                    self._render_mock_png(
                        job_dir / fname,
                        prompt=payload.prompt,
                        lora_name=lora_filename,
                        strength=float(strength),
                        seed=payload.seed,
                        template_name=payload.template_name,
                        extra_info=extra_mock_lines,
                    )
                    if stitch_ctx is not None:
                        self._stitch_refined_patch(job_dir / fname, *stitch_ctx)
                    last_prompt_id = f"mock_{job_id}_{idx}"
                    images_out.append(
                        {
                            "filename": fname,
                            "url": f"/media/outputs/{job_id}/{fname}",
                            "lora_strength": float(strength),
                            "seed": payload.seed,
                        }
                    )
                else:
                    prompt_id, saved = await self._run_live_comfy(rendered, job_dir, f"s{idx}_{strength:.2f}")
                    last_prompt_id = prompt_id
                    for fname in saved:
                        if stitch_ctx is not None:
                            self._stitch_refined_patch(job_dir / fname, *stitch_ctx)
                        images_out.append(
                            {
                                "filename": fname,
                                "url": f"/media/outputs/{job_id}/{fname}",
                                "lora_strength": float(strength),
                                "seed": payload.seed,
                            }
                        )

                self.generation_progress = {
                    "job_id": job_id, "completed": idx + 1, "total": len(strengths), "images": len(images_out)
                }

            self.db.execute(
                """
                UPDATE generation_jobs
                SET status = ?, output_images_json = ?, comfy_prompt_id = ?
                WHERE id = ?
                """,
                ("completed", json.dumps(images_out), last_prompt_id, job_id),
            )
        except Exception as exc:
            self.db.execute(
                "UPDATE generation_jobs SET status = ?, error_message = ? WHERE id = ?",
                ("failed", str(exc), job_id),
            )
            raise
        finally:
            self.generation_progress = None
            await self.gpu_lock.release(job_id)

        row = self.db.fetchone("SELECT * FROM generation_jobs WHERE id = ?", (job_id,))
        return self._row_to_out(row)  # type: ignore[arg-type]
