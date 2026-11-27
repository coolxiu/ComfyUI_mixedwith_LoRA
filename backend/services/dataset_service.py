from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from backend.db.database import Database
from backend.db.models import DatasetCreate, DatasetImageOut, DatasetOut

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def sanitize_filename(filename: str) -> str:
    """Prevent path traversal and enforce a safe single-segment filename."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError(f"Invalid filename: {filename!r}")
    name = Path(filename).name
    if name != filename or name.startswith("."):
        raise ValueError(f"Invalid filename: {filename!r}")
    return name


class DatasetService:
    def __init__(self, db: Database, data_dir: Path) -> None:
        self.db = db
        self.datasets_root = Path(data_dir) / "datasets"
        self.datasets_root.mkdir(parents=True, exist_ok=True)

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
