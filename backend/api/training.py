from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.core.gpu_lock import GPUBusyError
from backend.db.models import TrainingJobCreate, TrainingJobOut

router = APIRouter(prefix="/api/training", tags=["training"])


@router.get("/presets")
def list_presets(request: Request) -> List[Dict[str, Any]]:
    return request.app.state.trainer_runner.list_presets()


@router.get("/jobs", response_model=List[TrainingJobOut])
def list_jobs(request: Request) -> List[TrainingJobOut]:
    return request.app.state.trainer_runner.list_jobs()


@router.get("/jobs/{job_id}", response_model=TrainingJobOut)
def get_job(job_id: str, request: Request) -> TrainingJobOut:
    job = request.app.state.trainer_runner.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found")
    return job


@router.post("/jobs", response_model=TrainingJobOut)
async def start_job(payload: TrainingJobCreate, request: Request) -> TrainingJobOut:
    runner = request.app.state.trainer_runner
    try:
        return await runner.start_job(payload)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except GPUBusyError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, request: Request) -> dict:
    ok = await request.app.state.trainer_runner.cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Running job not found")
    return {"cancelled": True}


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str, request: Request) -> dict:
    try:
        ok = request.app.state.trainer_runner.delete_job(job_id)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if not ok:
        raise HTTPException(status_code=404, detail="Training job not found")
    return {"deleted": True}


@router.get("/jobs/{job_id}/logs")
async def stream_logs(job_id: str, request: Request) -> StreamingResponse:
    runner = request.app.state.trainer_runner
    job = runner.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found")

    log_path = Path(job.log_path)

    async def event_stream():
        offset = 0
        while True:
            if await request.is_disconnected():
                break
            if log_path.exists():
                content = log_path.read_text(encoding="utf-8", errors="replace")
                if len(content) > offset:
                    chunk = content[offset:]
                    offset = len(content)
                    for line in chunk.splitlines():
                        yield f"data: {line}\n\n"
            current = runner.get_job(job_id)
            if current and current.status in ("completed", "failed", "cancelled"):
                yield f"event: done\ndata: {current.status}\n\n"
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
