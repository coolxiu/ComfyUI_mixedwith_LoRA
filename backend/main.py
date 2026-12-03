from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import datasets, generation, loras, system, training
from backend.core.config import AppConfig, load_config
from backend.core.gpu_lock import SingleGPULock
from backend.db.database import Database
from backend.services.comfy_client import ComfyUIClient
from backend.services.dataset_service import DatasetService
from backend.services.lora_sync import LoRASyncService
from backend.services.trainer.runner import TrainerRunner


def create_app(
    config: Optional[AppConfig] = None,
    base_dir: Optional[Path] = None,
    mock_tick_sleep: float = 0.15,
) -> FastAPI:
    root = Path(base_dir or Path.cwd()).resolve()
    cfg = config or load_config(root / "config.yaml")

    data_dir = cfg.resolve_path(cfg.storage.data_dir, base_dir=root)
    workflows_dir = cfg.resolve_path(cfg.storage.workflows_dir, base_dir=root)
    presets_dir = cfg.resolve_path(cfg.storage.presets_dir, base_dir=root)
    comfy_loras_dir = cfg.resolve_path(cfg.comfyui.loras_dir, base_dir=root)

    (data_dir / "datasets").mkdir(parents=True, exist_ok=True)
    (data_dir / "outputs").mkdir(parents=True, exist_ok=True)
    (data_dir / "inputs").mkdir(parents=True, exist_ok=True)

    db = Database(data_dir / "studio.db")
    gpu_lock = SingleGPULock()
    caption_py = cfg.trainers.ai_toolkit.python_executable or cfg.trainers.kohya.python_executable
    dataset_service = DatasetService(
        db,
        data_dir,
        caption_python=caption_py,
        blip_model_path=cfg.captioning.blip_model_path,
    )
    lora_sync = LoRASyncService(db, comfy_loras_dir, sync_mode=cfg.comfyui.lora_sync_mode)
    comfy_client = ComfyUIClient(
        cfg=cfg,
        db=db,
        gpu_lock=gpu_lock,
        lora_sync=lora_sync,
        workflows_dir=workflows_dir,
        data_dir=data_dir,
    )
    trainer_runner = TrainerRunner(
        cfg=cfg,
        db=db,
        gpu_lock=gpu_lock,
        dataset_service=dataset_service,
        lora_sync=lora_sync,
        comfy_controller=comfy_client,
        data_dir=data_dir,
        presets_dir=presets_dir,
        mock_tick_sleep=mock_tick_sleep,
    )

    app = FastAPI(title="ComfyUI + LoRA Studio", version="0.1.0")

    @app.middleware("http")
    async def disable_static_cache(request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, must-revalidate"
        return response
    app.state.config = cfg
    app.state.db = db
    app.state.gpu_lock = gpu_lock
    app.state.dataset_service = dataset_service
    app.state.lora_sync = lora_sync
    app.state.comfy_client = comfy_client
    app.state.trainer_runner = trainer_runner

    app.include_router(system.router)
    app.include_router(datasets.router)
    app.include_router(training.router)
    app.include_router(loras.router)
    app.include_router(generation.router)

    app.mount("/media/datasets", StaticFiles(directory=str(data_dir / "datasets")), name="dataset_media")
    app.mount("/media/outputs", StaticFiles(directory=str(data_dir / "outputs")), name="output_media")
    app.mount("/media/inputs", StaticFiles(directory=str(data_dir / "inputs")), name="input_media")

    frontend_dir = root / "frontend"
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/")
        def serve_index():
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()
