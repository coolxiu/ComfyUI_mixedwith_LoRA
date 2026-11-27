from __future__ import annotations

from typing import Any, Dict
from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/status")
async def get_system_status(request: Request) -> Dict[str, Any]:
    gpu = request.app.state.gpu_lock.get_status().model_dump()
    comfy = await request.app.state.comfy_client.check_health()
    cfg = request.app.state.config
    return {
        "gpu": gpu,
        "comfyui": comfy,
        "default_trainer": cfg.trainers.default_backend,
        "lora_sync_mode": cfg.comfyui.lora_sync_mode,
    }


@router.get("/comfy-env")
async def inspect_comfy_environment(request: Request) -> Dict[str, Any]:
    try:
        return await request.app.state.comfy_client.inspect_environment()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to query ComfyUI /object_info: {e}")
