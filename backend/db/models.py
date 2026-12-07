from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DatasetCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    trigger_word: str = ""
    base_model_family: str = Field(default="sdxl", pattern="^(sdxl|flux)$")


class DatasetOut(BaseModel):
    id: str
    name: str
    trigger_word: str
    base_model_family: str
    dir_path: str
    image_count: int
    created_at: str


class DatasetImageOut(BaseModel):
    filename: str
    image_url: str
    caption: str


class CaptionUpdate(BaseModel):
    caption: str


class BatchCaptionsUpdate(BaseModel):
    captions: Dict[str, str]


class TriggerWordApply(BaseModel):
    trigger_word: Optional[str] = None


class AutoCaptionRequest(BaseModel):
    backend: str = Field(default="mock", pattern="^(mock|florence2)$")
    strip_identity_traits: bool = True
    overwrite: bool = True
    model_id: str = "microsoft/Florence-2-base"


class TrainingJobCreate(BaseModel):
    dataset_id: str
    name: str = Field(..., min_length=1, max_length=120)
    trainer_backend: str = Field(default="mock", pattern="^(mock|ai_toolkit|kohya)$")
    preset_name: str = "sdxl_16gb"
    base_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    steps: int = Field(default=800, ge=10, le=50000)
    learning_rate: float = Field(default=1e-4, gt=0.0, lt=1.0)
    lora_rank: int = Field(default=16, ge=4, le=128)
    resolution: Optional[int] = Field(default=None, ge=512, le=2048)


class TrainingJobOut(BaseModel):
    id: str
    dataset_id: str
    name: str
    trainer_backend: str
    base_model: str
    preset_name: str
    params: Dict[str, Any]
    status: str
    progress: int
    phase: str = ""
    log_path: str
    output_lora_path: str
    error_message: str
    created_at: str
    finished_at: Optional[str] = None


class LoRAOut(BaseModel):
    id: str
    name: str
    filename: str
    file_path: str
    synced_comfy_path: str
    base_model_family: str
    trigger_word: str
    training_job_id: Optional[str] = None
    created_at: str


class GenerationCreate(BaseModel):
    template_name: str = "sdxl_lora_basic.json"
    lora_id: Optional[str] = None
    lora_2_id: Optional[str] = None
    lora_2_name: Optional[str] = None
    lora_2_strength: float = Field(default=0.0, ge=0.0, le=2.0)
    lora_3_id: Optional[str] = None
    lora_3_name: Optional[str] = None
    lora_3_strength: float = Field(default=0.0, ge=0.0, le=2.0)
    input_image: Optional[str] = None
    mask_image: Optional[str] = None
    crop_and_stitch: bool = False
    pose_image: Optional[str] = None
    denoise: float = Field(default=0.80, ge=0.05, le=1.0)
    controlnet_strength: float = Field(default=0.75, ge=0.0, le=2.0)
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    lora_strength: float = Field(default=0.8, ge=0.0, le=2.0)
    strength_sweep: Optional[List[float]] = None
    seed: int = Field(default=42, ge=0)
    steps: int = Field(default=20, ge=1, le=150)


class GeneratedImageItem(BaseModel):
    filename: str
    url: str
    lora_strength: float
    seed: int


class GenerationJobOut(BaseModel):
    id: str
    lora_id: Optional[str] = None
    template_name: str
    prompt: str
    negative_prompt: str
    lora_strength: float
    seed: int
    steps: int
    status: str
    output_images: List[GeneratedImageItem]
    comfy_prompt_id: str
    error_message: str
    created_at: str
