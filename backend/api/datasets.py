from __future__ import annotations

from typing import List
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from backend.db.models import (
    AutoCaptionRequest,
    BatchCaptionsUpdate,
    CaptionUpdate,
    DatasetCreate,
    DatasetImageOut,
    DatasetOut,
    TriggerWordApply,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("", response_model=List[DatasetOut])
def list_datasets(request: Request) -> List[DatasetOut]:
    return request.app.state.dataset_service.list_datasets()


@router.post("", response_model=DatasetOut)
def create_dataset(payload: DatasetCreate, request: Request) -> DatasetOut:
    return request.app.state.dataset_service.create_dataset(payload)


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str, request: Request) -> dict:
    ok = request.app.state.dataset_service.delete_dataset(dataset_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {"deleted": True}


@router.get("/{dataset_id}/images", response_model=List[DatasetImageOut])
def list_images(dataset_id: str, request: Request) -> List[DatasetImageOut]:
    try:
        return request.app.state.dataset_service.list_images(dataset_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found")


@router.post("/{dataset_id}/images", response_model=List[DatasetImageOut])
async def upload_images(
    dataset_id: str,
    request: Request,
    files: List[UploadFile] = File(...),
) -> List[DatasetImageOut]:
    svc = request.app.state.dataset_service
    uploaded: List[DatasetImageOut] = []
    for f in files:
        content = await f.read()
        try:
            item = svc.add_image(dataset_id, f.filename or "", content)
            uploaded.append(item)
        except KeyError:
            raise HTTPException(status_code=404, detail="Dataset not found")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    return uploaded


@router.put("/{dataset_id}/images/{filename}/caption", response_model=DatasetImageOut)
def update_caption(
    dataset_id: str,
    filename: str,
    payload: CaptionUpdate,
    request: Request,
) -> DatasetImageOut:
    svc = request.app.state.dataset_service
    try:
        return svc.update_caption(dataset_id, filename, payload.caption)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Image not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.put("/{dataset_id}/captions")
def update_captions_batch(
    dataset_id: str,
    payload: BatchCaptionsUpdate,
    request: Request,
) -> dict:
    svc = request.app.state.dataset_service
    try:
        return svc.update_captions_batch(dataset_id, payload.captions)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{dataset_id}/apply-trigger")
def apply_trigger_word(
    dataset_id: str,
    payload: TriggerWordApply,
    request: Request,
) -> dict:
    svc = request.app.state.dataset_service
    try:
        return svc.apply_trigger_word(dataset_id, payload.trigger_word)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found")


@router.post("/{dataset_id}/auto-caption")
def auto_caption_dataset(
    dataset_id: str,
    payload: AutoCaptionRequest,
    request: Request,
) -> dict:
    svc = request.app.state.dataset_service
    try:
        return svc.auto_caption_dataset(
            dataset_id=dataset_id,
            backend=payload.backend,
            strip_identity=payload.strip_identity_traits,
            overwrite=payload.overwrite,
            model_id=payload.model_id,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=501, detail=str(e))
