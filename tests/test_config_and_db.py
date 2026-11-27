from __future__ import annotations

from pathlib import Path
from backend.core.config import load_config
from backend.db.database import Database


def test_load_default_config(tmp_path: Path):
    cfg = load_config(tmp_path / "nonexistent.yaml")
    assert cfg.server.host == "0.0.0.0"
    assert cfg.server.port == 8000
    assert cfg.comfyui.mock_mode is True
    assert cfg.comfyui.lora_sync_mode == "copy"
    assert cfg.trainers.default_backend == "mock"


def test_load_config_env_override(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("comfyui:\n  base_url: http://127.0.0.1:8188\n  mock_mode: true\n", encoding="utf-8")
    monkeypatch.setenv("COMFYUI_BASE_URL", "http://192.168.1.50:8188")
    monkeypatch.setenv("COMFYUI_MOCK_MODE", "false")
    cfg = load_config(cfg_file)
    assert cfg.comfyui.base_url == "http://192.168.1.50:8188"
    assert cfg.comfyui.mock_mode is False


def test_database_initializes_all_tables(tmp_path: Path):
    db = Database(tmp_path / "studio.db")
    rows = db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
    names = {r["name"] for r in rows}
    assert {"datasets", "training_jobs", "loras", "generation_jobs"}.issubset(names)
