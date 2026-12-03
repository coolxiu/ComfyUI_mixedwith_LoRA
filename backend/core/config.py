from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import yaml
from pydantic import BaseModel, Field


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class ComfyUIConfig(BaseModel):
    base_url: str = "http://127.0.0.1:8188"
    loras_dir: str = "./data/comfyui_loras"
    lora_sync_mode: str = "copy"  # "copy" | "symlink"
    mock_mode: bool = True


class TrainerBackendConfig(BaseModel):
    python_executable: str = ""
    repo_path: str = ""


class TrainersConfig(BaseModel):
    default_backend: str = "mock"
    mock: TrainerBackendConfig = Field(default_factory=TrainerBackendConfig)
    ai_toolkit: TrainerBackendConfig = Field(default_factory=TrainerBackendConfig)
    kohya: TrainerBackendConfig = Field(default_factory=TrainerBackendConfig)

    def get_backend(self, name: str) -> TrainerBackendConfig:
        mapping: Dict[str, TrainerBackendConfig] = {
            "mock": self.mock,
            "ai_toolkit": self.ai_toolkit,
            "kohya": self.kohya,
        }
        if name not in mapping:
            raise ValueError(f"Unknown trainer backend: {name}")
        return mapping[name]


class StorageConfig(BaseModel):
    data_dir: str = "./data"
    workflows_dir: str = "./workflows"
    presets_dir: str = "./presets"


class CaptioningConfig(BaseModel):
    blip_model_path: str = "Salesforce/blip-image-captioning-large"


class AppConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    comfyui: ComfyUIConfig = Field(default_factory=ComfyUIConfig)
    trainers: TrainersConfig = Field(default_factory=TrainersConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    captioning: CaptioningConfig = Field(default_factory=CaptioningConfig)

    def resolve_path(self, raw_path: str, base_dir: Optional[Path] = None) -> Path:
        p = Path(raw_path).expanduser()
        if p.is_absolute():
            return p
        root = base_dir or Path.cwd()
        return (root / p).resolve()


def load_config(config_path: Optional[Path] = None) -> AppConfig:
    """Load AppConfig from YAML file with optional environment overrides."""
    path = config_path or Path(os.environ.get("STUDIO_CONFIG", "config.yaml"))
    raw: dict = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            if isinstance(loaded, dict):
                raw = loaded

    cfg = AppConfig(**raw)

    # Environment variable overrides for convenient LAN / deployment switching
    if os.environ.get("COMFYUI_BASE_URL"):
        cfg.comfyui.base_url = os.environ["COMFYUI_BASE_URL"]
    if os.environ.get("COMFYUI_MOCK_MODE") is not None:
        cfg.comfyui.mock_mode = os.environ["COMFYUI_MOCK_MODE"].lower() in ("1", "true", "yes")
    if os.environ.get("STUDIO_DATA_DIR"):
        cfg.storage.data_dir = os.environ["STUDIO_DATA_DIR"]
    if os.environ.get("COMFYUI_LORAS_DIR"):
        cfg.comfyui.loras_dir = os.environ["COMFYUI_LORAS_DIR"]

    return cfg
