from __future__ import annotations

from pathlib import Path
import pytest

from backend.core.config import AppConfig
from backend.core.gpu_lock import SingleGPULock
from backend.db.database import Database
from backend.db.models import GenerationCreate
from backend.services.comfy_client import ComfyUIClient, substitute_placeholders
from backend.services.lora_sync import LoRASyncService


def test_substitute_placeholders_preserves_types_and_escapes_quotes():
    tpl = {
        "3": {"inputs": {"seed": "{{SEED}}", "steps": "{{STEPS}}"}},
        "6": {"inputs": {"text": "style: {{PROMPT}}"}},
        "10": {"inputs": {"lora_name": "{{LORA_NAME}}", "strength_model": "{{LORA_STRENGTH}}"}},
    }
    rendered = substitute_placeholders(
        tpl,
        {
            "SEED": 1234,
            "STEPS": 25,
            "PROMPT": 'a "quoted"\nmultiline prompt',
            "LORA_NAME": "my_lora.safetensors",
            "LORA_STRENGTH": 0.75,
        },
    )
    assert rendered["3"]["inputs"]["seed"] == 1234
    assert isinstance(rendered["3"]["inputs"]["seed"], int)
    assert rendered["10"]["inputs"]["strength_model"] == 0.75
    assert '"quoted"\nmultiline' in rendered["6"]["inputs"]["text"]


@pytest.mark.asyncio
async def test_mock_strength_sweep_and_template_validation(tmp_path: Path):
    cfg = AppConfig()
    db = Database(tmp_path / "studio.db")
    lock = SingleGPULock()
    lora_sync = LoRASyncService(db, tmp_path / "comfy_loras")
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "sdxl_lora_basic.json").write_text(
        Path("workflows/sdxl_lora_basic.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    client = ComfyUIClient(cfg, db, lock, lora_sync, workflows_dir=wf_dir, data_dir=tmp_path / "data")

    # Invalid template upload rejected
    with pytest.raises(ValueError, match="Invalid JSON"):
        client.save_template("broken.json", b"{not valid json")
    with pytest.raises(ValueError, match="Invalid filename"):
        client.save_template("../evil.json", b'{"1": {}}')

    # Strength sweep generates 3 mock PNGs and releases lock
    job = await client.generate(
        GenerationCreate(
            template_name="sdxl_lora_basic.json",
            prompt="inkstyle cyberpunk city at night",
            strength_sweep=[0.4, 0.7, 1.0],
            seed=777,
        )
    )
    assert job.status == "completed"
    assert len(job.output_images) == 3
    assert [img.lora_strength for img in job.output_images] == [0.4, 0.7, 1.0]
    assert lock.get_status().status == "idle"
    for img in job.output_images:
        assert (tmp_path / "data" / "outputs" / job.id / img.filename).exists()


@pytest.mark.asyncio
async def test_parse_object_info_and_snapshot(tmp_path: Path):
    sample = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sdxl_v1.safetensors"]]}}},
        "UNETLoader": {"input": {"required": {"unet_name": [["flux1-dev-fp8.safetensors"]]}}},
        "LoraLoader": {"input": {"required": {"lora_name": [["style_a.safetensors", "char_b.safetensors"]]}}},
        "VAELoader": {"input": {"required": {"vae_name": [["ae.safetensors"]]}}},
        "DualCLIPLoader": {"input": {"required": {"clip_name1": [["t5xxl_fp8.safetensors"]]}}},
        "KSampler": {"input": {"required": {"sampler_name": [["euler", "dpmpp_2m"]]}}},
    }
    parsed = ComfyUIClient.parse_object_info(sample)
    assert parsed["checkpoints"] == ["sdxl_v1.safetensors"]
    assert parsed["unets"] == ["flux1-dev-fp8.safetensors"]
    assert parsed["loras"] == ["style_a.safetensors", "char_b.safetensors"]
    assert parsed["node_count"] == 6

    cfg = AppConfig()
    db = Database(tmp_path / "studio.db")
    lock = SingleGPULock()
    lora_sync = LoRASyncService(db, tmp_path / "comfy_loras")
    client = ComfyUIClient(cfg, db, lock, lora_sync, workflows_dir=tmp_path / "wf", data_dir=tmp_path / "data")
    env = await client.inspect_environment()
    assert env["reachable"] is True
    assert Path(env["snapshot_path"]).exists()
