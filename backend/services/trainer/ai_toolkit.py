from __future__ import annotations

from pathlib import Path, PurePosixPath
import re
from typing import List

import yaml

from backend.core.config import TrainerBackendConfig
from backend.services.trainer.base import BaseTrainer, TrainSpec


class AiToolkitTrainer(BaseTrainer):
    """Adapter for ostris/ai-toolkit supporting Flux.1 (FP8) and SDXL on 16GB RTX 5080."""

    name = "ai_toolkit"

    def __init__(self, backend_cfg: TrainerBackendConfig) -> None:
        self.backend_cfg = backend_cfg

    def _safe_run_name(self, spec: TrainSpec) -> str:
        safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in spec.job_name).strip("_")
        return f"{safe or 'lora'}_{spec.job_id[-6:]}"

    def expected_output_lora(self, spec: TrainSpec) -> Path:
        run_name = self._safe_run_name(spec)
        return spec.output_dir / run_name / f"{run_name}.safetensors"

    def prepare_config(self, spec: TrainSpec, work_dir: Path) -> Path:
        work_dir.mkdir(parents=True, exist_ok=True)
        run_name = self._safe_run_name(spec)
        is_flux = spec.base_model_family == "flux"

        ai_cfg = {
            "job": "extension",
            "config": {
                "name": run_name,
                "process": [
                    {
                        "type": "sd_trainer",
                        "training_folder": str(spec.output_dir),
                        "device": "cuda:0",
                        "trigger_word": spec.trigger_word or None,
                        "network": {
                            "type": "lora",
                            "linear": spec.lora_rank,
                            "linear_alpha": spec.preset.get("lora_alpha", spec.lora_rank),
                        },
                        "save": {
                            "dtype": "float16",
                            "save_every": spec.preset.get("save_every", 250),
                            "max_step_saves_to_keep": 3,
                        },
                        "datasets": [
                            {
                                "folder_path": str(spec.dataset_dir),
                                "caption_ext": "txt",
                                "resolution": [spec.resolution],
                                "cache_latents_to_disk": True,
                            }
                        ],
                        "train": {
                            "batch_size": spec.preset.get("batch_size", 1),
                            "steps": spec.steps,
                            "gradient_accumulation_steps": spec.preset.get("gradient_accumulation_steps", 2),
                            "train_unet": True,
                            "train_text_encoder": False,
                            # Studio provides no preview prompts. Skip the toolkit's
                            # default sampling pass and its inference device switches.
                            "disable_sampling": True,
                            "cache_text_embeddings": True,
                            "gradient_checkpointing": True,
                            "noise_scheduler": "flowmatch" if is_flux else "ddpm",
                            "optimizer": spec.preset.get("optimizer", "adamw8bit"),
                            "lr": spec.learning_rate,
                            "dtype": spec.preset.get("mixed_precision", "bf16"),
                        },
                        "model": {
                            "name_or_path": spec.base_model,
                            "is_flux": is_flux,
                            "quantize": bool(spec.preset.get("quantize", is_flux)),
                            "low_vram": bool(spec.preset.get("low_vram", is_flux)),
                        },
                    }
                ],
            },
        }
        cfg_path = work_dir / f"{run_name}_ai_toolkit.yaml"
        cfg_path.write_text(yaml.safe_dump(ai_cfg, sort_keys=False), encoding="utf-8")
        return cfg_path

    def build_command(self, config_path: Path, spec: TrainSpec) -> List[str]:
        python_exe = self.backend_cfg.python_executable or "python"
        raw_repo_path = self.backend_cfg.repo_path or "."
        repo_path = PurePosixPath(raw_repo_path) if raw_repo_path.startswith("/") else Path(raw_repo_path)
        bootstrap = Path(__file__).with_name("ai_toolkit_bootstrap.py")
        return [python_exe, str(bootstrap), str(repo_path), str(config_path)]

    def parse_progress(self, log_line: str, total_steps: int):
        # Only the named training bar is authoritative. Model/cache tqdm bars
        # may also reach 100%, but are not training steps.
        line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", log_line)
        match = re.search(r"(?:^|\]\s*)[\w-]+_[0-9a-f]{6}:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+)\s*\[", line)
        if not match or total_steps <= 0:
            return None
        current, total = map(int, match.groups())
        if total != total_steps or not 0 <= current <= total:
            return None
        # Completion is only committed after successful exit and artifact sync.
        return min(99, current * 100 // total)
