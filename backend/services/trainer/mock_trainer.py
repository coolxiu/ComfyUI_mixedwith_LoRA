from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

from backend.services.trainer.base import BaseTrainer, TrainSpec

MOCK_WORKER_SCRIPT = """
import json, struct, sys, time
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
total_steps = int(cfg["steps"])
out_path = Path(cfg["output_lora"])
out_path.parent.mkdir(parents=True, exist_ok=True)
tick_sleep = float(cfg.get("tick_sleep", 0.15))

print(f"[mock-trainer] Starting LoRA job '{cfg['job_name']}' on base={cfg['base_model']}", flush=True)
print(f"[mock-trainer] Dataset={cfg['dataset_dir']} rank={cfg['lora_rank']} lr={cfg['learning_rate']}", flush=True)

checkpoints = 10
for i in range(1, checkpoints + 1):
    step = max(1, int(total_steps * i / checkpoints))
    loss = round(0.45 - 0.03 * i, 4)
    print(f"[mock-trainer] step {step}/{total_steps} | loss={loss:.4f} | vram=11.4GB/16.0GB", flush=True)
    time.sleep(tick_sleep)

# Write a minimal valid safetensors file with metadata header (0 tensors)
header = json.dumps({
    "__metadata__": {
        "job_id": cfg["job_id"],
        "job_name": cfg["job_name"],
        "base_model": cfg["base_model"],
        "trigger_word": cfg["trigger_word"],
        "mock": "true",
    }
}).encode("utf-8")
with out_path.open("wb") as f:
    f.write(struct.pack("<Q", len(header)))
    f.write(header)

print(f"[mock-trainer] Saved LoRA to {out_path}", flush=True)
"""


class MockTrainer(BaseTrainer):
    """Zero-GPU simulator that produces realistic logs and a valid dummy .safetensors file."""

    name = "mock"

    def __init__(self, tick_sleep: float = 0.15) -> None:
        self.tick_sleep = tick_sleep

    def expected_output_lora(self, spec: TrainSpec) -> Path:
        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in spec.job_name).strip("_") or spec.job_id
        return spec.output_dir / f"{safe_name}_{spec.job_id[-6:]}.safetensors"

    def prepare_config(self, spec: TrainSpec, work_dir: Path) -> Path:
        work_dir.mkdir(parents=True, exist_ok=True)
        worker_path = work_dir / "mock_worker.py"
        worker_path.write_text(MOCK_WORKER_SCRIPT.strip() + "\n", encoding="utf-8")

        cfg_path = work_dir / "mock_config.json"
        payload = {
            "job_id": spec.job_id,
            "job_name": spec.job_name,
            "dataset_dir": str(spec.dataset_dir),
            "base_model": spec.base_model,
            "trigger_word": spec.trigger_word,
            "steps": spec.steps,
            "learning_rate": spec.learning_rate,
            "lora_rank": spec.lora_rank,
            "output_lora": str(self.expected_output_lora(spec)),
            "tick_sleep": self.tick_sleep,
        }
        cfg_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return cfg_path

    def build_command(self, config_path: Path, spec: TrainSpec) -> List[str]:
        worker_path = config_path.parent / "mock_worker.py"
        return [sys.executable, str(worker_path), str(config_path)]
