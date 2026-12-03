from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.db.database import Database
from backend.db.models import DatasetCreate, DatasetImageOut, DatasetOut

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

# Facial & body-type descriptors stripped during portrait auto-captioning
# so the LoRA trigger word locks tightly onto the subject's identity rather than leaking into generic text tokens.
IDENTITY_TRAIT_PATTERNS = [
    # Facial features (eyes, eyebrows, nose, lips, jawline, cheeks, ears, skin tone)
    r"\b(?:big|small|large|round|almond|bright|dark|brown|blue|green|hazel|black|narrow|wide|deep[- ]set)\s+eyes?\b",
    r"\b(?:thick|thin|arched|bushy|dark|light)\s+eyebrows?\b",
    r"\b(?:small|large|pointed|flat|straight|button|broad|wide|long)\s+nose\b",
    r"\b(?:full|thin|plump|red|pink|rosy)\s+lips?\b",
    r"\b(?:sharp|soft|square|oval|round|chiseled|narrow|broad)\s+(?:jawline|jaw|face|chin|cheekbones?)\b",
    r"\b(?:fair|pale|tan|tanned|olive|dark|brown|light|porcelain|smooth|freckled)\s+skin\b",
    r"\b(?:freckles|dimples|moles?|double eyelids?|single eyelids?|high cheekbones?)\b",
    # Hair descriptors
    r"\b(?:long|short|medium|shoulder[- ]length|curly|wavy|straight|messy|black|brown|blonde|red|gray|grey|dark|light|dyed)\s+(?:(?:curly|wavy|straight|black|brown|blonde|dark|light)\s+)?hair\b",
    # Body type / build / height descriptors
    r"\b(?:slim|slender|skinny|thin|petite|curvy|athletic|muscular|chubby|plump|heavy|stocky|tall|short|lean|broad[- ]shouldered|hourglass)\s*(?:build|body|figure|frame|physique|waist|shoulders?)?\b",
    r"\b(?:wide|narrow)\s+(?:shoulders|hips)\b",
]
_COMPILED_TRAIT_PATTERNS = [re.compile(p, re.IGNORECASE) for p in IDENTITY_TRAIT_PATTERNS]


def strip_identity_traits(caption: str) -> str:
    """Remove facial/hair/body-type descriptors while preserving clothing, pose, lighting, and scene."""
    cleaned = caption
    for pat in _COMPILED_TRAIT_PATTERNS:
        cleaned = pat.sub("", cleaned)
    # Clean up dangling conjunctions / repeated commas / extra whitespace
    cleaned = re.sub(r"\b(arafed|araffe)\b", "a", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\byoung girl\b", "woman", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bwith\s*(?=,|$|\.)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bwith\s+and\b", "with", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\ba\s+a\b", "a", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.])", r"\1", cleaned)
    return cleaned.strip(" ,.")


CAPTION_SUBPROCESS_SCRIPT = r"""
import json, sys
from pathlib import Path
import torch
from PIL import Image
from transformers import PretrainedConfig

if not hasattr(PretrainedConfig, "forced_bos_token_id"):
    PretrainedConfig.forced_bos_token_id = None

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
image_paths = [Path(p) for p in payload["images"]]
model_id = payload["model_id"]
blip_model_path = payload.get("blip_model_path") or "Salesforce/blip-image-captioning-large"
out_path = Path(payload["out_json"])

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

import transformers
tf_major = int(str(getattr(transformers, "__version__", "4")).split(".")[0])

use_blip = tf_major >= 5 or "blip" in model_id.lower()
if not use_blip:
    try:
        from transformers import AutoModelForCausalLM, AutoProcessor
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, trust_remote_code=True
        ).to(device)
        prompt = "<DETAILED_CAPTION>"
        def run_one(image):
            inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, dtype)
            ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=200,
                num_beams=3,
            )
            text = processor.batch_decode(ids, skip_special_tokens=False)[0]
            return str(processor.post_process_generation(text, task=prompt, image_size=(image.width, image.height)).get(prompt, "")).strip()
    except Exception:
        use_blip = True

if use_blip:
    from transformers import BlipProcessor, BlipForConditionalGeneration
    blip_id = model_id if "blip" in model_id.lower() else blip_model_path
    processor = BlipProcessor.from_pretrained(blip_id)
    model = BlipForConditionalGeneration.from_pretrained(blip_id, torch_dtype=dtype).to(device)
    def run_one(image):
        inputs = processor(image, return_tensors="pt").to(device, dtype)
        ids = model.generate(**inputs, max_new_tokens=80)
        return processor.decode(ids[0], skip_special_tokens=True).strip()

results = {}
for p in image_paths:
    image = Image.open(p).convert("RGB")
    results[str(p)] = run_one(image)

out_path.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
"""


def sanitize_filename(filename: str) -> str:
    """Prevent path traversal and enforce a safe single-segment filename."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError(f"Invalid filename: {filename!r}")
    name = Path(filename).name
    if name != filename or name.startswith("."):
        raise ValueError(f"Invalid filename: {filename!r}")
    return name


class DatasetService:
    def __init__(
        self,
        db: Database,
        data_dir: Path,
        caption_python: str = "",
        blip_model_path: str = "Salesforce/blip-image-captioning-large",
    ) -> None:
        self.db = db
        self.datasets_root = Path(data_dir) / "datasets"
        self.datasets_root.mkdir(parents=True, exist_ok=True)
        self.caption_python = caption_python
        self.blip_model_path = blip_model_path

    def create_dataset(self, payload: DatasetCreate) -> DatasetOut:
        dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
        ds_dir = (self.datasets_root / dataset_id).resolve()
        ds_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).isoformat()

        self.db.execute(
            """
            INSERT INTO datasets (id, name, trigger_word, base_model_family, dir_path, image_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                payload.name.strip(),
                payload.trigger_word.strip(),
                payload.base_model_family,
                str(ds_dir),
                0,
                now,
            ),
        )
        return self.get_dataset(dataset_id)  # type: ignore[return-value]

    def list_datasets(self) -> List[DatasetOut]:
        rows = self.db.fetchall("SELECT * FROM datasets ORDER BY created_at DESC")
        return [DatasetOut(**r) for r in rows]

    def get_dataset(self, dataset_id: str) -> Optional[DatasetOut]:
        row = self.db.fetchone("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
        return DatasetOut(**row) if row else None

    def delete_dataset(self, dataset_id: str) -> bool:
        ds = self.get_dataset(dataset_id)
        if not ds:
            return False
        ds_dir = Path(ds.dir_path)
        if ds_dir.exists() and ds_dir.is_dir():
            shutil.rmtree(ds_dir)
        self.db.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        return True

    def _recount_images(self, dataset_id: str, ds_dir: Path) -> int:
        count = sum(
            1
            for p in ds_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
        )
        self.db.execute("UPDATE datasets SET image_count = ? WHERE id = ?", (count, dataset_id))
        return count

    def add_image(self, dataset_id: str, filename: str, content: bytes, caption: str = "") -> DatasetImageOut:
        ds = self.get_dataset(dataset_id)
        if not ds:
            raise KeyError(f"Dataset not found: {dataset_id}")

        safe_name = sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTS:
            raise ValueError(f"Unsupported image extension: {ext}")

        ds_dir = Path(ds.dir_path)
        ds_dir.mkdir(parents=True, exist_ok=True)
        img_path = ds_dir / safe_name
        img_path.write_bytes(content)

        txt_path = img_path.with_suffix(".txt")
        initial_caption = caption.strip() if caption else ds.trigger_word
        if not txt_path.exists() or caption:
            txt_path.write_text(initial_caption, encoding="utf-8")

        self._recount_images(dataset_id, ds_dir)
        return DatasetImageOut(
            filename=safe_name,
            image_url=f"/media/datasets/{dataset_id}/{safe_name}",
            caption=txt_path.read_text(encoding="utf-8"),
        )

    def list_images(self, dataset_id: str) -> List[DatasetImageOut]:
        ds = self.get_dataset(dataset_id)
        if not ds:
            raise KeyError(f"Dataset not found: {dataset_id}")
        ds_dir = Path(ds.dir_path)
        if not ds_dir.exists():
            return []

        items: List[DatasetImageOut] = []
        for p in sorted(ds_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS:
                txt_path = p.with_suffix(".txt")
                caption = txt_path.read_text(encoding="utf-8") if txt_path.exists() else ""
                items.append(
                    DatasetImageOut(
                        filename=p.name,
                        image_url=f"/media/datasets/{dataset_id}/{p.name}",
                        caption=caption,
                    )
                )
        return items

    def update_caption(self, dataset_id: str, filename: str, caption: str) -> DatasetImageOut:
        ds = self.get_dataset(dataset_id)
        if not ds:
            raise KeyError(f"Dataset not found: {dataset_id}")
        safe_name = sanitize_filename(filename)
        img_path = Path(ds.dir_path) / safe_name
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {safe_name}")
        txt_path = img_path.with_suffix(".txt")
        txt_path.write_text(caption.strip(), encoding="utf-8")
        return DatasetImageOut(
            filename=safe_name,
            image_url=f"/media/datasets/{dataset_id}/{safe_name}",
            caption=caption.strip(),
        )

    def update_captions_batch(self, dataset_id: str, captions: Dict[str, str]) -> Dict[str, int]:
        ds = self.get_dataset(dataset_id)
        if not ds:
            raise KeyError(f"Dataset not found: {dataset_id}")
        ds_dir = Path(ds.dir_path)
        saved = 0
        for filename, cap in captions.items():
            safe_name = sanitize_filename(filename)
            img_path = ds_dir / safe_name
            if not img_path.exists():
                continue
            img_path.with_suffix(".txt").write_text(cap.strip(), encoding="utf-8")
            saved += 1
        return {"saved": saved}

    def apply_trigger_word(self, dataset_id: str, trigger_word: Optional[str] = None) -> Dict[str, int]:
        ds = self.get_dataset(dataset_id)
        if not ds:
            raise KeyError(f"Dataset not found: {dataset_id}")
        tw = (trigger_word if trigger_word is not None else ds.trigger_word).strip()
        if not tw:
            return {"updated": 0}

        ds_dir = Path(ds.dir_path)
        updated = 0
        for p in sorted(ds_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS:
                txt_path = p.with_suffix(".txt")
                existing = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else ""
                if not existing:
                    new_text = tw
                elif existing.lower().startswith(tw.lower()):
                    continue
                else:
                    new_text = f"{tw}, {existing}"
                txt_path.write_text(new_text, encoding="utf-8")
                updated += 1
        return {"updated": updated}

    def _caption_with_florence2(self, image_paths: List[Path], model_id: str) -> Dict[Path, str]:
        # Prefer isolated trainer venv python (which already has RTX 5080 torch+transformers)
        # so Studio's lightweight .venv doesn't need duplicate 4GB ML packages and VRAM frees on exit.
        py_exe = self.caption_python if (self.caption_python and Path(self.caption_python).exists()) else sys.executable
        work_dir = image_paths[0].parent / ".caption_tmp"
        work_dir.mkdir(parents=True, exist_ok=True)
        script_path = work_dir / "run_caption.py"
        in_json = work_dir / "input.json"
        out_json = work_dir / "output.json"

        script_path.write_text(CAPTION_SUBPROCESS_SCRIPT.strip() + "\n", encoding="utf-8")
        in_json.write_text(
            json.dumps(
                {
                    "images": [str(p) for p in image_paths],
                    "model_id": model_id,
                    "blip_model_path": self.blip_model_path,
                    "out_json": str(out_json),
                }
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [py_exe, str(script_path), str(in_json)],
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout or "").strip()[-500:]
                raise RuntimeError(
                    f"Auto-caption failed using {py_exe}: {err_tail or 'exit ' + str(proc.returncode)}"
                )
            raw_map = json.loads(out_json.read_text(encoding="utf-8"))
            return {Path(k): str(v) for k, v in raw_map.items()}
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def auto_caption_dataset(
        self,
        dataset_id: str,
        backend: str = "mock",
        strip_identity: bool = True,
        overwrite: bool = True,
        model_id: str = "microsoft/Florence-2-base",
    ) -> Dict[str, Any]:
        ds = self.get_dataset(dataset_id)
        if not ds:
            raise KeyError(f"Dataset not found: {dataset_id}")

        ds_dir = Path(ds.dir_path)
        image_paths = [
            p for p in sorted(ds_dir.iterdir())
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
        ]
        if not image_paths:
            return {"updated": 0, "backend": backend, "strip_identity_traits": strip_identity}

        targets = [
            p for p in image_paths
            if overwrite or not p.with_suffix(".txt").exists() or not p.with_suffix(".txt").read_text(encoding="utf-8").strip()
        ]
        if not targets:
            return {"updated": 0, "backend": backend, "strip_identity_traits": strip_identity}

        if backend == "mock":
            raw_captions = {
                p: (
                    f"a portrait photo of a slim person with dark eyes, long black hair, "
                    f"and fair skin wearing a casual jacket in soft indoor lighting ({p.stem})"
                )
                for p in targets
            }
        elif backend == "florence2":
            raw_captions = self._caption_with_florence2(targets, model_id=model_id)
        else:
            raise ValueError(f"Unsupported auto-caption backend: {backend}")

        tw = ds.trigger_word.strip()
        updated = 0
        for p, raw in raw_captions.items():
            final_cap = strip_identity_traits(raw) if strip_identity else raw.strip()
            if tw:
                if final_cap and not final_cap.lower().startswith(tw.lower()):
                    final_cap = f"{tw}, {final_cap}"
                elif not final_cap:
                    final_cap = tw
            p.with_suffix(".txt").write_text(final_cap, encoding="utf-8")
            updated += 1

        return {
            "updated": updated,
            "backend": backend,
            "strip_identity_traits": strip_identity,
        }
