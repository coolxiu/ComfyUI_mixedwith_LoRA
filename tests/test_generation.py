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


@pytest.mark.asyncio
async def test_flux_portrait_refine_multi_lora_and_reference_image(tmp_path: Path):
    cfg = AppConfig()
    db = Database(tmp_path / "studio.db")
    lock = SingleGPULock()
    lora_sync = LoRASyncService(db, tmp_path / "comfy_loras")

    # Register 3 LoRAs: subject + skin + anatomy
    src1 = tmp_path / "subject.safetensors"
    src2 = tmp_path / "skin.safetensors"
    src3 = tmp_path / "anatomy.safetensors"
    for p in (src1, src2, src3):
        p.write_bytes(b"fake")
    l1 = lora_sync.register_and_sync(src1, "Subject", "flux", "zjh_person")
    l2 = lora_sync.register_and_sync(src2, "RealSkin", "flux", "")
    l3 = lora_sync.register_and_sync(src3, "Anatomy", "flux", "")

    client = ComfyUIClient(
        cfg,
        db,
        lock,
        lora_sync,
        workflows_dir=Path("workflows").resolve(),
        data_dir=tmp_path / "data",
    )

    # Missing input_image should be rejected cleanly before acquiring GPU lock
    with pytest.raises(ValueError, match="requires an input_image"):
        await client.generate(
            GenerationCreate(
                template_name="flux_portrait_refine.json",
                lora_id=l1.id,
                prompt="zjh_person standing naturally",
            )
        )
    assert lock.get_status().status == "idle"

    # Upload reference portrait + pose image
    up_src = await client.upload_input_image("selfie.png", b"\x89PNG\r\n\x1a\nfake")
    up_pose = await client.upload_input_image("openpose_arms_down.png", b"\x89PNG\r\n\x1a\nfake")

    # Verify workflow rendering maps all 3 LoRAs, images, denoise, and ControlNet strength
    rendered = client.render_workflow(
        "flux_portrait_refine.json",
        {
            "PROMPT": "zjh_person standing naturally, hands lowered",
            "NEGATIVE_PROMPT": "",
            "LORA_NAME": l1.filename,
            "LORA_STRENGTH": 0.85,
            "LORA_2_NAME": l2.filename,
            "LORA_2_STRENGTH": 0.4,
            "LORA_3_NAME": l3.filename,
            "LORA_3_STRENGTH": 0.35,
            "INPUT_IMAGE": up_src["filename"],
            "POSE_IMAGE": up_pose["filename"],
            "DENOISE": 0.80,
            "CONTROLNET_STRENGTH": 0.75,
            "SEED": 42,
            "STEPS": 24,
        },
    )
    assert rendered["4"]["inputs"]["lora_name"] == "subject.safetensors"
    assert rendered["5"]["inputs"]["lora_name"] == "skin.safetensors"
    assert rendered["6"]["inputs"]["lora_name"] == "anatomy.safetensors"
    assert rendered["7"]["inputs"]["image"] == up_src["filename"]
    assert rendered["9"]["inputs"]["image"] == up_pose["filename"]
    assert rendered["13"]["inputs"]["strength"] == 0.75
    assert rendered["14"]["inputs"]["denoise"] == 0.80
    assert rendered["17"]["class_type"] == "FaceDetailer"

    # Execute mock generation end-to-end
    job = await client.generate(
        GenerationCreate(
            template_name="flux_portrait_refine.json",
            lora_id=l1.id,
            lora_2_id=l2.id,
            lora_2_strength=0.4,
            lora_3_id=l3.id,
            lora_3_strength=0.35,
            input_image=up_src["filename"],
            pose_image=up_pose["filename"],
            denoise=0.80,
            controlnet_strength=0.75,
            prompt="zjh_person standing naturally, hands lowered",
            strength_sweep=[0.7, 0.9],
            seed=42,
        )
    )
    assert job.status == "completed"
    assert len(job.output_images) == 2
    assert lock.get_status().status == "idle"


def test_flux_photoreal_studio_two_pass_workflow_renders(tmp_path: Path):
    cfg = AppConfig()
    db = Database(tmp_path / "studio.db")
    lock = SingleGPULock()
    lora_sync = LoRASyncService(db, tmp_path / "comfy_loras")
    client = ComfyUIClient(cfg, db, lock, lora_sync, workflows_dir=Path("workflows").resolve(), data_dir=tmp_path / "data")

    rendered = client.render_workflow(
        "flux_photoreal_studio.json",
        {
            "PROMPT": "little_C, raw candid portrait",
            "LORA_NAME": "little_C.safetensors",
            "LORA_STRENGTH": 0.85,
            "LORA_2_NAME": "little_C.safetensors",
            "LORA_2_STRENGTH": 0.0,
            "SEED": 42,
            "STEPS": 26,
        },
    )
    assert rendered["9"]["class_type"] == "ModelSamplingFlux"
    assert rendered["10"]["inputs"]["guidance"] == 2.2
    assert rendered["11"]["inputs"]["sampler_name"] == "dpmpp_2m"
    assert rendered["11"]["inputs"]["scheduler"] == "beta"
    assert rendered["13"]["class_type"] == "ImageScaleBy"
    assert rendered["16"]["inputs"]["guidance"] == 2.3
    assert rendered["17"]["inputs"]["denoise"] == 0.20

    locked = client.render_workflow(
        "flux_lockface_real_texture.json",
        {
            "PROMPT": "little_C, candid cafe portrait",
            "LORA_NAME": "little_C.safetensors",
            "LORA_STRENGTH": 1.0,
            "LORA_2_NAME": "flux-RealismLora.safetensors",
            "LORA_2_STRENGTH": 0.8,
            "SEED": 42,
            "STEPS": 22,
        },
    )
    assert locked["4"]["inputs"]["strength_model"] == 1.0
    assert locked["10"]["inputs"]["strength_model"] == 0.72
    assert locked["11"]["inputs"]["lora_name"] == "flux-RealismLora.safetensors"
    assert locked["11"]["inputs"]["strength_model"] == 0.8
    assert locked["18"]["inputs"]["denoise"] == 0.18


@pytest.mark.asyncio
async def test_flux_inpaint_lora_template_and_mask_validation(tmp_path):
    cfg = AppConfig(mock_comfyui=True)
    db = Database(tmp_path / "app.db")
    lock = SingleGPULock()
    lora_sync = LoRASyncService(db, tmp_path / "comfy_loras")
    lora_file = tmp_path / "little_C.safetensors"
    lora_file.write_bytes(b"fake")
    lora = lora_sync.register_and_sync(lora_file, name="little_C", base_model_family="flux")

    client = ComfyUIClient(
        cfg,
        db,
        lock,
        lora_sync,
        workflows_dir=Path("workflows").resolve(),
        data_dir=tmp_path / "data",
    )

    with pytest.raises(ValueError, match="mask_image"):
        await client.generate(
            GenerationCreate(
                template_name="flux_fp8_inpaint_lora.json",
                lora_id=lora.id,
                input_image="mirror.jpg",
                denoise=0.90,
                prompt="little_C, moving phone slightly lower",
                steps=22,
            )
        )

    job = await client.generate(
        GenerationCreate(
            template_name="flux_fp8_inpaint_lora.json",
            lora_id=lora.id,
            input_image="mirror.jpg",
            mask_image="inpaint_mask.png",
            denoise=0.90,
            prompt="little_C, moving phone slightly lower",
            steps=22,
        )
    )
    assert job.status == "completed"
    assert len(job.output_images) == 1

    rendered = client.render_workflow(
        "flux_fp8_inpaint_lora.json",
        {
            "PROMPT": "little_C, holding phone lower",
            "LORA_NAME": "little_C.safetensors",
            "LORA_STRENGTH": 0.95,
            "LORA_2_NAME": "little_C.safetensors",
            "LORA_2_STRENGTH": 0.0,
            "INPUT_IMAGE": "mirror.jpg",
            "MASK_IMAGE": "inpaint_mask.png",
            "DENOISE": 0.9,
            "SEED": 42,
            "STEPS": 22,
        },
    )
    assert rendered["16"]["class_type"] == "DifferentialDiffusion"
    assert rendered["17"]["inputs"]["image"] == "inpaint_mask.png"
    assert rendered["20"]["class_type"] == "SetLatentNoiseMask"
    assert rendered["7"]["inputs"]["denoise"] == 0.9

    kontext = client.render_workflow(
        "flux_kontext_edit_lora.json",
        {
            "PROMPT": "remove the smartphone and lower her arm naturally, reveal little_C full face",
            "LORA_NAME": "little_C.safetensors",
            "LORA_STRENGTH": 0.9,
            "LORA_2_NAME": "little_C.safetensors",
            "LORA_2_STRENGTH": 0.0,
            "INPUT_IMAGE": "mirror.jpg",
            "SEED": 42,
            "STEPS": 24,
        },
    )
    assert kontext["1"]["inputs"]["unet_name"] == "flux1-dev-kontext_fp8_scaled.safetensors"
    assert kontext["10"]["class_type"] == "FluxKontextImageScale"
    assert kontext["12"]["class_type"] == "ReferenceLatent"
    assert kontext["7"]["inputs"]["denoise"] == 1.0

    # Verify Crop-and-Stitch preserves outside pixels and stitches back to exact original WxH
    import io
    from PIL import Image, ImageDraw

    base_im = Image.new("RGB", (600, 900), (20, 80, 180))
    base_buf = io.BytesIO()
    base_im.save(base_buf, format="PNG")
    up_base = await client.upload_input_image("fullbody.png", base_buf.getvalue())

    mask_im = Image.new("RGB", (600, 900), (0, 0, 0))
    ImageDraw.Draw(mask_im).ellipse((260, 220, 340, 300), fill=(255, 255, 255))
    mask_buf = io.BytesIO()
    mask_im.save(mask_buf, format="PNG")
    up_mask = await client.upload_input_image("face_mask.png", mask_buf.getvalue())

    stitched_job = await client.generate(
        GenerationCreate(
            template_name="flux_fp8_inpaint_lora.json",
            lora_id=lora.id,
            input_image=up_base["filename"],
            mask_image=up_mask["filename"],
            crop_and_stitch=True,
            denoise=0.58,
            prompt="little_C, gentle natural smile",
            steps=22,
        )
    )
    assert stitched_job.status == "completed"
    out_file = tmp_path / "data" / "outputs" / stitched_job.id / stitched_job.output_images[0].filename
    out_im = Image.open(out_file).convert("RGB")
    assert out_im.size == (600, 900)
    assert out_im.getpixel((10, 10)) == (20, 80, 180)
    assert out_im.getpixel((580, 880)) == (20, 80, 180)
    assert out_im.getpixel((300, 260)) != (20, 80, 180)

    allinone = client.render_workflow(
        "flux_kontext_pose_face_allinone.json",
        {
            "PROMPT": "Full-body wide shot from head to shoes, remove smartphone",
            "LORA_NAME": "little_C_a100_v3.safetensors",
            "LORA_STRENGTH": 1.0,
            "LORA_2_NAME": "little_C_a100_v3.safetensors",
            "LORA_2_STRENGTH": 0.0,
            "INPUT_IMAGE": "mirror.jpg",
            "DENOISE": 0.72,
            "SEED": 42,
            "STEPS": 28,
        },
    )
    assert allinone["1"]["inputs"]["unet_name"] == "flux1-dev-kontext_fp8_scaled.safetensors"
    assert allinone["16"]["inputs"]["scale_by"] == 1.5
    assert allinone["20"]["inputs"]["unet_name"] == "CyberRealistic_Flux_V2.5_FP8.safetensors"
    assert allinone["27"]["class_type"] == "FaceDetailer"
    assert allinone["27"]["inputs"]["denoise"] == 0.72
