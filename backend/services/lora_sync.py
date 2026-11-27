from __future__ import annotations

import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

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
        if synced.exists() or synced.is_symlink():
            synced.unlink()
        self.db.execute("DELETE FROM loras WHERE id = ?", (lora_id,))
        return True
