from __future__ import annotations

from pathlib import Path
import pytest
import yaml

from backend.core.config import AppConfig, TrainerBackendConfig
from backend.core.gpu_lock import SingleGPULock
from backend.db.database import Database
from backend.db.models import DatasetCreate, TrainingJobCreate
from backend.services.dataset_service import DatasetService
from backend.services.lora_sync import LoRASyncService
from backend.services.trainer.ai_toolkit import AiToolkitTrainer
from backend.services.trainer.base import TrainSpec
from backend.services.trainer.kohya import KohyaTrainer
from backend.services.trainer.runner import TrainerRunner


@pytest.mark.asyncio
async def test_mock_training_end_to_end_and_sync(tmp_path: Path):
    cfg = AppConfig()
    db = Database(tmp_path / "studio.db")
    lock = SingleGPULock()
    ds_svc = DatasetService(db, tmp_path / "data")
    lora_dir = tmp_path / "comfy_loras"
    lora_sync = LoRASyncService(db, lora_dir, sync_mode="copy")

    ds = ds_svc.create_dataset(DatasetCreate(name="Ink Style", trigger_word="inkstyle", base_model_family="flux"))
    ds_svc.add_image(ds.id, "01.png", b"\x89PNG\r\n\x1a\nfake", caption="inkstyle mountain")

    runner = TrainerRunner(
        cfg=cfg,
        db=db,
        gpu_lock=lock,
        dataset_service=ds_svc,
        lora_sync=lora_sync,
        data_dir=tmp_path / "data",
        presets_dir=Path("presets"),
        mock_tick_sleep=0.02,
    )

    job = await runner.start_job(
        TrainingJobCreate(
            dataset_id=ds.id,
            name="Ink LoRA v1",
            trainer_backend="mock",
            preset_name="flux_fp8_16gb",
            base_model="black-forest-labs/FLUX.1-dev",
            steps=100,
        )
    )
    assert job.status == "running"

    done = await runner.wait_for_job(job.id, timeout=10.0)
    assert done is not None
    assert done.status == "completed"
    assert done.progress == 100
    assert Path(done.output_lora_path).exists()
    assert lock.get_status().status == "idle"

    loras = lora_sync.list_loras()
    assert len(loras) == 1
    assert loras[0].trigger_word == "inkstyle"
    assert loras[0].base_model_family == "flux"


@pytest.mark.asyncio
async def test_cancel_training_releases_gpu_lock(tmp_path: Path):
    cfg = AppConfig()
    db = Database(tmp_path / "studio.db")
    lock = SingleGPULock()
    ds_svc = DatasetService(db, tmp_path / "data")
    lora_sync = LoRASyncService(db, tmp_path / "comfy_loras")
    ds = ds_svc.create_dataset(DatasetCreate(name="Slow", trigger_word="slow"))

    runner = TrainerRunner(
        cfg=cfg,
        db=db,
        gpu_lock=lock,
        dataset_service=ds_svc,
        lora_sync=lora_sync,
        data_dir=tmp_path / "data",
        presets_dir=Path("presets"),
        mock_tick_sleep=0.5,
    )

    job = await runner.start_job(TrainingJobCreate(dataset_id=ds.id, name="Cancel Me", trainer_backend="mock"))
    assert lock.get_status().status == "training"

    ok = await runner.cancel_job(job.id)
    assert ok is True
    assert lock.get_status().status == "idle"
    assert runner.get_job(job.id).status == "cancelled"

    # Deleting a finished/cancelled job removes DB record and run directory
    assert runner.delete_job(job.id) is True
    assert runner.get_job(job.id) is None


def test_ai_toolkit_and_kohya_adapters(tmp_path: Path):
    spec = TrainSpec(
        job_id="train_1234567890",
        job_name="My Style",
        dataset_dir=tmp_path / "ds",
        output_dir=tmp_path / "out",
        base_model="black-forest-labs/FLUX.1-dev",
        base_model_family="flux",
        trigger_word="mystyle",
        steps=1000,
        learning_rate=1e-4,
        lora_rank=16,
        resolution=1024,
        preset={"quantize": True, "low_vram": True},
    )

    ai_adapter = AiToolkitTrainer(TrainerBackendConfig(python_executable="/venv/bin/python", repo_path="/opt/ai-toolkit"))
    ai_cfg_path = ai_adapter.prepare_config(spec, tmp_path / "work_ai")
    parsed = yaml.safe_load(ai_cfg_path.read_text(encoding="utf-8"))
    assert parsed["config"]["process"][0]["model"]["is_flux"] is True
    assert parsed["config"]["process"][0]["model"]["quantize"] is True
    process = parsed["config"]["process"][0]
    assert process["datasets"][0]["cache_latents_to_disk"] is True
    assert process["train"]["cache_text_embeddings"] is True
    assert process["train"]["disable_sampling"] is True
    assert process["save"]["save_every"] == 250
    assert process["datasets"][0]["resolution"] == [spec.resolution]
    assert process["network"]["linear"] == spec.lora_rank
    assert process["train"]["lr"] == spec.learning_rate
    assert process["train"]["steps"] == spec.steps
    command = ai_adapter.build_command(ai_cfg_path, spec)
    assert command[0] == "/venv/bin/python"
    assert command[1].endswith("ai_toolkit_bootstrap.py")
    assert command[2:] == ["/opt/ai-toolkit", str(ai_cfg_path)]

    kohya_adapter = KohyaTrainer(TrainerBackendConfig(python_executable="/venv/bin/python", repo_path="/opt/sd-scripts"))
    with pytest.raises(ValueError, match="only supports SDXL"):
        kohya_adapter.prepare_config(spec, tmp_path / "work_kohya")

    spec.base_model_family = "sdxl"
    spec.base_model = "stabilityai/stable-diffusion-xl-base-1.0"
    kohya_cfg = kohya_adapter.prepare_config(spec, tmp_path / "work_kohya")
    cmd = kohya_adapter.build_command(kohya_cfg, spec)
    assert "sdxl_train_network.py" in " ".join(cmd)
    assert "--gradient_checkpointing" in cmd
