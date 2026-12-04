from __future__ import annotations

import os
import json
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, List, Optional

from backend.db.database import Database
from backend.db.models import LoRAOut


class LoRASyncService:
    def __init__(self, db: Database, comfy_loras_dir: Path, sync_mode: str = "copy") -> None:
        self.db = db
        self.comfy_loras_dir = Path(comfy_loras_dir).resolve()
        self.comfy_loras_dir.mkdir(parents=True, exist_ok=True)
        self.sync_mode = sync_mode if sync_mode in ("copy", "symlink") else "copy"

    def register_and_sync(
        self,
        source_path: Path,
        name: str,
        base_model_family: str = "sdxl",
        trigger_word: str = "",
        training_job_id: Optional[str] = None,
    ) -> LoRAOut:
        src = Path(source_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Trained LoRA file not found: {src}")

        dest = self.comfy_loras_dir / src.name
        if src != dest:
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            if self.sync_mode == "symlink" and os.name != "nt":
                dest.symlink_to(src)
            else:
                shutil.copy2(src, dest)

        lora_id = f"lora_{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        self.db.execute(
            """
            INSERT INTO loras (id, name, filename, file_path, synced_comfy_path, base_model_family, trigger_word, training_job_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lora_id,
                name,
                src.name,
                str(src),
                str(dest),
                base_model_family,
                trigger_word,
                training_job_id,
                now,
            ),
        )
        return self.get_lora(lora_id)  # type: ignore[return-value]

    def list_loras(self) -> List[LoRAOut]:
        rows = self.db.fetchall("SELECT * FROM loras ORDER BY created_at DESC")
        return [LoRAOut(**r) for r in rows]

    def upload_lora(
        self, stream: BinaryIO, filename: str, family: str, trigger_word: str
    ) -> LoRAOut:
        if (
            not filename.lower().endswith(".safetensors")
            or len(filename) > 200
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', filename)
            or not filename[:-len(".safetensors")].strip(" .")
            or re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])", filename.split(".")[0].rstrip())
        ):
            raise ValueError("请选择文件名有效的 .safetensors 权重。")

        header_size = int.from_bytes(stream.read(8), "little")
        if not 2 <= header_size <= 100_000_000:
            raise ValueError("无效的 safetensors 文件头。")
        try:
            header = json.loads(stream.read(header_size))
        except (ValueError, UnicodeError) as exc:
            raise ValueError("无效的 safetensors 文件头。") from exc
        stream.seek(0, os.SEEK_END)
        data_size = stream.tell() - 8 - header_size
        if (
            not isinstance(header, dict)
            or not any(
                isinstance(tensor, dict)
                and isinstance(tensor.get("data_offsets"), list)
                and len(tensor["data_offsets"]) == 2
                and all(type(offset) is int for offset in tensor["data_offsets"])
                and 0 <= tensor["data_offsets"][0] < tensor["data_offsets"][1] <= data_size
                for key, tensor in header.items() if key != "__metadata__"
            )
        ):
            raise ValueError("safetensors 权重为空或已损坏。")
        stream.seek(0)
        dest = self.comfy_loras_dir / filename
        if dest.exists() or dest.is_symlink() or self.db.fetchone(
            "SELECT id FROM loras WHERE lower(filename) = lower(?)", (filename,)
        ):
            raise FileExistsError(filename)

        with tempfile.NamedTemporaryFile(dir=self.comfy_loras_dir, suffix=".upload", delete=False) as tmp:
            staging = Path(tmp.name)
            try:
                shutil.copyfileobj(stream, tmp, length=1024 * 1024)
                tmp.close()
                if os.name == "nt":
                    staging.rename(dest)
                else:
                    os.link(staging, dest)
                try:
                    return self.register_and_sync(dest, dest.stem, family, trigger_word)
                except Exception:
                    dest.unlink(missing_ok=True)
                    raise
            finally:
                tmp.close()
                staging.unlink(missing_ok=True)

    def get_lora(self, lora_id: str) -> Optional[LoRAOut]:
        row = self.db.fetchone("SELECT * FROM loras WHERE id = ?", (lora_id,))
        return LoRAOut(**row) if row else None

    def scan_comfy_loras(self) -> int:
        """Import any unregistered .safetensors files already present in comfyui.loras_dir."""
        existing = {r["filename"] for r in self.db.fetchall("SELECT filename FROM loras")}
        added = 0
        for p in sorted(self.comfy_loras_dir.glob("*.safetensors")):
            if p.name not in existing:
                lora_id = f"lora_{uuid.uuid4().hex[:10]}"
                now = datetime.now(timezone.utc).isoformat()
                self.db.execute(
                    """
                    INSERT INTO loras (id, name, filename, file_path, synced_comfy_path, base_model_family, trigger_word, training_job_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (lora_id, p.stem, p.name, str(p), str(p), "sdxl", "", None, now),
                )
                added += 1
        return added

    def delete_lora(self, lora_id: str) -> bool:
        lora = self.get_lora(lora_id)
        if not lora:
            return False
        synced = Path(lora.synced_comfy_path)
        synced.unlink(missing_ok=True)
        self.db.execute("DELETE FROM loras WHERE id = ?", (lora_id,))
        return True
