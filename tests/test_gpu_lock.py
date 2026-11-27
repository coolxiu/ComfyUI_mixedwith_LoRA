from __future__ import annotations

import pytest
from backend.core.gpu_lock import GPUBusyError, SingleGPULock


class FakeComfyController:
    def __init__(self, queue_response):
        self.queue_response = queue_response
        self.free_called = False

    async def get_queue(self):
        return self.queue_response

    async def free_memory(self) -> bool:
        self.free_called = True
        return True


@pytest.mark.asyncio
async def test_acquire_and_release_basic():
    lock = SingleGPULock()
    assert lock.get_status().status == "idle"

    await lock.acquire("generating", "gen-1")
    assert lock.get_status().status == "generating"
    assert lock.get_status().active_job_id == "gen-1"

    with pytest.raises(GPUBusyError):
        await lock.acquire("training", "train-1")

    await lock.release("gen-1")
    assert lock.get_status().status == "idle"


@pytest.mark.asyncio
async def test_training_frees_idle_comfyui_vram():
    lock = SingleGPULock()
    comfy = FakeComfyController(queue_response={"queue_running": [], "queue_pending": []})

    await lock.acquire("training", "train-1", comfy_controller=comfy)
    assert comfy.free_called is True
    assert lock.get_status().status == "training"


@pytest.mark.asyncio
async def test_training_rejects_when_comfyui_busy():
    lock = SingleGPULock()
    comfy = FakeComfyController(queue_response={"queue_running": [["active-run"]], "queue_pending": []})

    with pytest.raises(GPUBusyError, match="ComfyUI currently has an active job"):
        await lock.acquire("training", "train-2", comfy_controller=comfy)

    assert comfy.free_called is False
    assert lock.get_status().status == "idle"


@pytest.mark.asyncio
async def test_training_proceeds_when_comfyui_unreachable():
    lock = SingleGPULock()
    comfy = FakeComfyController(queue_response=None)

    await lock.acquire("training", "train-3", comfy_controller=comfy)
    assert comfy.free_called is False
    assert lock.get_status().status == "training"
