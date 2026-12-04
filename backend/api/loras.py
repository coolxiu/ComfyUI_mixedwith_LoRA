from __future__ import annotations

from typing import List, Literal
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from backend.db.models import LoRAOut

router = APIRouter(prefix="/api/loras", tags=["loras"])


@router.get("", response_model=List[LoRAOut])
def list_loras(request: Request) -> List[LoRAOut]:
    return request.app.state.lora_sync.list_loras()


@router.post("/scan")
def scan_loras(request: Request) -> dict:
    added = request.app.state.lora_sync.scan_comfy_loras()
    return {"added": added}


@router.post("/upload", response_model=LoRAOut, status_code=201)
def upload_lora(
    request: Request,
    file: UploadFile = File(...),
    base_model_family: Literal["flux", "sdxl"] = Form(...),
    trigger_word: str = Form(""),
) -> LoRAOut:
    try:
        return request.app.state.lora_sync.upload_lora(
            file.file, file.filename or "", base_model_family, trigger_word.strip()
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail="同名 LoRA 已存在，请更换文件名。") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail="无法保存 LoRA，请检查目录权限和剩余磁盘空间。") from exc


@router.delete("/{lora_id}")
def delete_lora(lora_id: str, request: Request) -> dict:
    try:
        ok = request.app.state.lora_sync.delete_lora(lora_id)
    except OSError as exc:
        raise HTTPException(status_code=500, detail="无法删除权重文件，请检查文件是否被占用。") from exc
    if not ok:
        raise HTTPException(status_code=404, detail="LoRA not found")
    return {"deleted": True}
