from __future__ import annotations

from pathlib import Path
import pytest

from backend.db.database import Database
from backend.db.models import DatasetCreate
from backend.services.dataset_service import DatasetService, strip_identity_traits


def test_dataset_crud_and_captions(tmp_path: Path):
    db = Database(tmp_path / "studio.db")
    svc = DatasetService(db, tmp_path / "data")

    ds = svc.create_dataset(DatasetCreate(name="Cyberpunk Cat", trigger_word="cybcat", base_model_family="flux"))
    assert ds.image_count == 0

    img = svc.add_image(ds.id, "01.png", b"\x89PNG\r\n\x1a\nfake", caption="a cat in neon rain")
    assert img.filename == "01.png"
    assert img.caption == "a cat in neon rain"
    assert svc.get_dataset(ds.id).image_count == 1

    updated = svc.update_caption(ds.id, "01.png", "a fluffy cat in neon rain")
    assert updated.caption == "a fluffy cat in neon rain"

    res = svc.apply_trigger_word(ds.id)
    assert res["updated"] == 1
    imgs = svc.list_images(ds.id)
    assert imgs[0].caption == "cybcat, a fluffy cat in neon rain"

    # Re-applying should be idempotent
    res2 = svc.apply_trigger_word(ds.id)
    assert res2["updated"] == 0

    assert svc.delete_dataset(ds.id) is True
    assert svc.get_dataset(ds.id) is None


def test_dataset_rejects_path_traversal(tmp_path: Path):
    db = Database(tmp_path / "studio.db")
    svc = DatasetService(db, tmp_path / "data")
    ds = svc.create_dataset(DatasetCreate(name="Safe", trigger_word="safe"))

    with pytest.raises(ValueError):
        svc.add_image(ds.id, "../evil.png", b"123")
    with pytest.raises(ValueError):
        svc.add_image(ds.id, "sub/evil.png", b"123")
    with pytest.raises(ValueError):
        svc.add_image(ds.id, "script.exe", b"123")


def test_strip_identity_traits_and_auto_caption(tmp_path: Path):
    raw = "a slim woman with dark eyes, long black hair, sharp jawline, and fair skin wearing a denim jacket in a sunlit cafe"
    cleaned = strip_identity_traits(raw)
    assert "dark eyes" not in cleaned.lower()
    assert "long black hair" not in cleaned.lower()
    assert "sharp jawline" not in cleaned.lower()
    assert "fair skin" not in cleaned.lower()
    assert "slim" not in cleaned.lower()
    assert "denim jacket" in cleaned.lower()
    assert "sunlit cafe" in cleaned.lower()

    db = Database(tmp_path / "studio.db")
    svc = DatasetService(db, tmp_path / "data")
    ds = svc.create_dataset(DatasetCreate(name="Portrait Me", trigger_word="zjh_person", base_model_family="flux"))
    svc.add_image(ds.id, "me01.png", b"\x89PNG\r\n\x1a\nfake")

    res = svc.auto_caption_dataset(ds.id, backend="mock", strip_identity=True, overwrite=True)
    assert res["updated"] == 1
    cap = svc.list_images(ds.id)[0].caption
    assert cap.startswith("zjh_person,")
    assert "dark eyes" not in cap.lower()
    assert "long black hair" not in cap.lower()
    assert "casual jacket" in cap.lower()

    # Batch caption save
    saved = svc.update_captions_batch(ds.id, {"me01.png": "zjh_person, smiling outdoors"})
    assert saved["saved"] == 1
    assert svc.list_images(ds.id)[0].caption == "zjh_person, smiling outdoors"
