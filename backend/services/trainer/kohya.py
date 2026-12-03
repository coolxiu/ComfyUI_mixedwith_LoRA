from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import List

from backend.core.config import TrainerBackendConfig
from backend.services.trainer.base import BaseTrainer, TrainSpec


class KohyaTrainer(BaseTrainer):
    """Adapter for kohya_ss / sd-scripts (v1 supports SDXL on 16GB RTX 5080)."""

    name = "kohya"

    def __init__(self, backend_cfg: TrainerBackendConfig) -> None:
        self.backend_cfg = backend_cfg

    def _safe_run_name(self, spec: TrainSpec) -> str:
        safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in spec.job_name).strip("_")
        return f"{safe or 'lora'}_{spec.job_id[-6:]}"

    def expected_output_lora(self, spec: TrainSpec) -> Path:
        return spec.output_dir / f"{self._safe_run_name(spec)}.safetensors"

    def prepare_config(self, spec: TrainSpec, work_dir: Path) -> Path:
        if spec.base_model_family != "sdxl":
            raise ValueError(
                "KohyaTrainer v1 only supports SDXL datasets. Use 'ai_toolkit' for Flux.1 training."
            )
        work_dir.mkdir(parents=True, exist_ok=True)
        run_name = self._safe_run_name(spec)
        dataset_toml = work_dir / f"{run_name}_dataset.toml"
        toml_body = (
            "[general]\n"
            "enable_bucket = true\n"
            f"resolution = {spec.resolution}\n\n"
            "[[datasets]]\n"
            f"batch_size = {spec.preset.get('batch_size', 1)}\n\n"
            "  [[datasets.subsets]]\n"
            f"  image_dir = {json.dumps(str(spec.dataset_dir))}\n"
            "  caption_extension = \".txt\"\n"
            "  num_repeats = 1\n"
        )
        dataset_toml.write_text(toml_body, encoding="utf-8")
        return dataset_toml

    def build_command(self, config_path: Path, spec: TrainSpec) -> List[str]:
        python_exe = self.backend_cfg.python_executable or "python"
        raw_repo_path = self.backend_cfg.repo_path or "."
        repo_path = PurePosixPath(raw_repo_path) if raw_repo_path.startswith("/") else Path(raw_repo_path)
        script = repo_path / "sdxl_train_network.py"
        run_name = self._safe_run_name(spec)
        return [
            python_exe,
            "-m",
            "accelerate.commands.launch",
            "--num_cpu_threads_per_process",
            "2",
            str(script),
            "--pretrained_model_name_or_path",
            spec.base_model,
            "--dataset_config",
            str(config_path),
            "--output_dir",
            str(spec.output_dir),
            "--output_name",
            run_name,
            "--save_model_as",
            "safetensors",
            "--network_module",
            "networks.lora",
            "--network_dim",
            str(spec.lora_rank),
            "--network_alpha",
            str(spec.preset.get("lora_alpha", spec.lora_rank)),
            "--max_train_steps",
            str(spec.steps),
            "--learning_rate",
            str(spec.learning_rate),
            "--mixed_precision",
            str(spec.preset.get("mixed_precision", "bf16")),
            "--optimizer_type",
            "AdamW8bit",
            "--gradient_checkpointing",
            "--cache_latents",
        ]
