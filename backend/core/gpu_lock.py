from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Protocol

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class GPUBusyError(RuntimeError):
    """Raised when the single GPU is already held by another job or external ComfyUI run."""


class GPUStatus(BaseModel):
    status: str = "idle"  # "idle" | "training" | "generating"
    active_job_id: Optional[str] = None
    started_at: Optional[str] = None


class ComfyVRAMController(Protocol):
    async def get_queue(self) -> Optional[Dict[str, Any]]:
        """Return ComfyUI /queue JSON dict, or None if unreachable."""

    async def free_memory(self) -> bool:
        """Call ComfyUI POST /free to unload models from VRAM."""


class SingleGPULock:
    """Enforces strict mutual exclusion on a single 16GB GPU (e.g. RTX 5080).

    Before acquiring for training, checks external ComfyUI queue state:
    - If ComfyUI is unreachable: logs warning and proceeds (supports offline training).
    - If ComfyUI has active running jobs: raises GPUBusyError (never silently interrupts).
    - If ComfyUI is idle: calls /free to unload models from VRAM before starting training.
    """

    def __init__(self) -> None:
        self._guard = asyncio.Lock()
        self._status = GPUStatus()

    def get_status(self) -> GPUStatus:
        return GPUStatus(**self._status.model_dump())

    async def acquire(
        self,
        mode: str,
        job_id: str,
        comfy_controller: Optional[ComfyVRAMController] = None,
    ) -> None:
        if mode not in ("training", "generating"):
            raise ValueError(f"Unsupported GPU mode: {mode}")

        async with self._guard:
            if self._status.status != "idle":
                raise GPUBusyError(
                    f"GPU is busy ({self._status.status}, job={self._status.active_job_id}). "
                    "Wait for it to finish or cancel it first."
                )

            if mode == "training" and comfy_controller is not None:
                queue_info = await comfy_controller.get_queue()
                if queue_info is None:
                    logger.warning(
                        "ComfyUI is unreachable while acquiring GPU for training job %s; "
                        "proceeding assuming ComfyUI is stopped.",
                        job_id,
                    )
                else:
                    running = queue_info.get("queue_running") or []
                    if len(running) > 0:
                        raise GPUBusyError(
                            "ComfyUI currently has an active job running on the GPU. "
                            "Wait for ComfyUI to finish before starting LoRA training."
                        )
                    await comfy_controller.free_memory()

            self._status = GPUStatus(
                status=mode,
                active_job_id=job_id,
                started_at=datetime.now(timezone.utc).isoformat(),
            )

    async def release(self, job_id: str) -> None:
        async with self._guard:
            if self._status.active_job_id == job_id:
                self._status = GPUStatus(status="idle", active_job_id=None, started_at=None)
