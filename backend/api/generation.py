from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from backend.core.gpu_lock import GPUBusyError
from backend.db.models import GenerationCreate, GenerationJobOut

router = APIRouter(prefix="/api/generation", tags=["generation"])


@router.get("/templates")
def list_templates(request: Request) -> List[Dict[str, Any]]:
    return request.app.state.comfy_client.list_templates()


@router.post("/templates")
async def upload_template(request: Request, file: UploadFile = File(...)) -> Dict[str, Any]:
    content = await file.read()
    try:
        return request.app.state.comfy_client.save_template(file.filename or "", content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/upload-image")
async def upload_reference_image(request: Request, file: UploadFile = File(...)) -> Dict[str, Any]:
    content = await file.read()
    try:
        return await request.app.state.comfy_client.upload_input_image(file.filename or "", content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to upload image to ComfyUI: {e}")


@router.get("/jobs", response_model=List[GenerationJobOut])
def list_generation_jobs(request: Request) -> List[GenerationJobOut]:
    return request.app.state.comfy_client.list_jobs()


@router.get("/progress")
def generation_progress(request: Request) -> dict:
    return {"active": request.app.state.comfy_client.generation_progress}


@router.delete("/jobs/{job_id}")
def delete_generation_job(job_id: str, request: Request) -> dict:
    try:
        request.app.state.comfy_client.delete_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="生成记录不存在。") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"deleted": True}


@router.post("/jobs", response_model=GenerationJobOut)
async def create_generation_job(payload: GenerationCreate, request: Request) -> GenerationJobOut:
    client = request.app.state.comfy_client
    try:
        return await client.generate(payload)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except GPUBusyError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Generation failed: {e}")
