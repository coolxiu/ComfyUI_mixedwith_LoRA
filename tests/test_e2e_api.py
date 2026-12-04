from __future__ import annotations

import time
import json
from pathlib import Path
from fastapi.testclient import TestClient

from backend.core.config import AppConfig
from backend.main import create_app


def test_lora_upload_and_delete(tmp_path: Path):
    cfg = AppConfig()
    cfg.storage.data_dir = str(tmp_path / "data")
    loras = tmp_path / "loras"
    cfg.comfyui.loras_dir = str(loras)
    cfg.comfyui.mock_mode = True
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    weights = len(header).to_bytes(8, "little") + header + bytes(4)
    with TestClient(create_app(config=cfg, base_dir=Path.cwd())) as client:
        def upload(name, content):
            return client.post("/api/loras/upload", data={"base_model_family": "flux", "trigger_word": "portrait"},
                               files={"file": (name, content, "application/octet-stream")})

        assert upload("../portrait.safetensors", weights).status_code == 400
        assert upload("broken.safetensors", b"invalid").status_code == 400
        result = upload("portrait.safetensors", weights)
        assert result.status_code == 201
        asset = result.json()
        assert asset["base_model_family"] == "flux"
        assert asset["trigger_word"] == "portrait"
        assert upload("portrait.safetensors", weights).status_code == 409
        assert (loras / "portrait.safetensors").read_bytes() == weights
        assert client.get("/api/loras").json()[0]["id"] == asset["id"]
        assert client.delete(f"/api/loras/{asset['id']}").status_code == 200
        assert list(loras.iterdir()) == []
        assert client.get("/api/loras").json() == []
        assert client.post("/api/loras/scan").json()["added"] == 0


def test_full_studio_e2e_workflow(tmp_path: Path):
    cfg = AppConfig()
    cfg.storage.data_dir = str(tmp_path / "data")
    cfg.comfyui.loras_dir = str(tmp_path / "comfy_loras")
    cfg.storage.workflows_dir = str(Path("workflows").resolve())
    cfg.storage.presets_dir = str(Path("presets").resolve())
    cfg.comfyui.mock_mode = True

    app = create_app(config=cfg, base_dir=Path.cwd(), mock_tick_sleep=0.02)
    with TestClient(app) as client:
        # 1. Serve Web Console & System Status
        idx = client.get("/")
        assert idx.status_code == 200
        assert "ComfyUI + LoRA Studio" in idx.text

        status = client.get("/api/system/status").json()
        assert status["gpu"]["status"] == "idle"
        assert status["comfyui"]["mock_mode"] is True

        # 2. Create dataset & upload image + caption
        ds = client.post(
            "/api/datasets",
            json={"name": "E2E Style", "trigger_word": "e2estyle", "base_model_family": "sdxl"},
        ).json()
        up = client.post(
            f"/api/datasets/{ds['id']}/images",
            files=[("files", ("sample.png", b"\x89PNG\r\n\x1a\nfake", "image/png"))],
        )
        assert up.status_code == 200
        assert up.json()[0]["caption"] == "e2estyle"

        # 3. Start mock LoRA training & wait for completion
        job = client.post(
            "/api/training/jobs",
            json={
                "dataset_id": ds["id"],
                "name": "E2E LoRA",
                "trainer_backend": "mock",
                "preset_name": "sdxl_16gb",
                "steps": 50,
            },
        ).json()
        assert job["status"] == "running"

        for _ in range(50):
            cur = client.get(f"/api/training/jobs/{job['id']}").json()
            if cur["status"] == "completed":
                break
            time.sleep(0.05)
        assert cur["status"] == "completed"

        # 4. Verify LoRA auto-synced & registered
        loras = client.get("/api/loras").json()
        assert len(loras) == 1
        lora_id = loras[0]["id"]

        # 5. Run Strength Sweep generation using the newly trained LoRA
        gen = client.post(
            "/api/generation/jobs",
            json={
                "template_name": "sdxl_lora_basic.json",
                "lora_id": lora_id,
                "prompt": "e2estyle portrait in dramatic lighting",
                "strength_sweep": [0.4, 0.8, 1.0],
                "seed": 123,
            },
        )
        assert gen.status_code == 200
        gen_data = gen.json()
        assert gen_data["status"] == "completed"
        assert len(gen_data["output_images"]) == 3

        # 6. Verify generated mock image is actually served over /media/outputs
        img_resp = client.get(gen_data["output_images"][0]["url"])
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"
        path = f"/api/generation/jobs/{gen_data['id']}"
        assert client.delete(path).status_code == 200
        assert client.get("/api/generation/jobs").json() == []
        assert client.get(gen_data["output_images"][0]["url"]).status_code == 200
        assert client.delete(path).status_code == 404
