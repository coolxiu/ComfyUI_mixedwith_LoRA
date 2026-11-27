from __future__ import annotations

from typing import List
from fastapi import APIRouter, HTTPException, Request

from backend.db.models import LoRAOut

router = APIRouter(prefix="/api/loras", tags=["loras"])


@router.get("", response_model=List[LoRAOut])
def list_loras(request: Request) -> List[LoRAOut]:
    return request.app.state.lora_sync.list_loras()


@router.post("/scan")
def scan_loras(request: Request) -> dict:
    added = request.app.state.lora_sync.scan_comfy_loras()
    return {"added": added}


@router.delete("/{lora_id}")
def delete_lora(lora_id: str, request: Request) -> dict:
    ok = request.app.state.lora_sync.delete_lora(lora_id)
    if not ok:
        raise HTTPException(status_code=404, detail="LoRA not found")
    return {"deleted": True}
