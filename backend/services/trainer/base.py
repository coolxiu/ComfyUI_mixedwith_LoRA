from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TrainSpec:
    job_id: str
    job_name: str
    dataset_dir: Path
    output_dir: Path
    base_model: str
    base_model_family: str
    trigger_word: str
    steps: int
    learning_rate: float
    lora_rank: int
    resolution: int
    preset: Dict[str, Any]


class BaseTrainer(ABC):
    name: str = "base"

    @abstractmethod
    def prepare_config(self, spec: TrainSpec, work_dir: Path) -> Path:
        """Write trainer-specific config file and return its path."""

    @abstractmethod
    def build_command(self, config_path: Path, spec: TrainSpec) -> List[str]:
        """Return subprocess command list to run the training job."""

    @abstractmethod
    def expected_output_lora(self, spec: TrainSpec) -> Path:
        """Return expected .safetensors output path after successful run."""

    def parse_progress(self, log_line: str, total_steps: int) -> Optional[int]:
        """Extract 0-100 progress percentage from a log line if present."""
        m = re.search(r"step\s+(\d+)\s*/\s*(\d+)", log_line, re.IGNORECASE)
        if m:
            cur, tot = int(m.group(1)), max(int(m.group(2)), 1)
            return min(100, max(0, int(cur * 100 / tot)))
        m2 = re.search(r"(\d+)\s*%", log_line)
        if m2:
            return min(100, max(0, int(m2.group(1))))
        return None
