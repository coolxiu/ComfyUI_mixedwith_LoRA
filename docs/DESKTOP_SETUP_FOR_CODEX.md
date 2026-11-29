# Desktop RTX 5080 Setup Guide (For Codex)

> **Goal:** Set up the runtime environment, isolated LoRA trainer (`ai-toolkit`), ComfyUI model/node dependencies, and `config.yaml` on this **RTX 5080 (16GB VRAM, Blackwell `sm_120`)** desktop PC.

---

## 0. Critical Hardware Rule (RTX 5080 / Blackwell)

- **PyTorch & CUDA:** RTX 5080 (`sm_120`) **requires CUDA 12.8+ (`cu128`) and PyTorch 2.6/2.7+**. Do **NOT** install `cu121` or `cu124` PyTorch wheels, or `CUDA error: no kernel image is available for execution on the device` will occur.
- **Process Isolation:** Keep **ComfyUI**, **this Studio backend (`.venv`)**, and **`ai-toolkit`** in **separate** virtual environments. Never install `ai-toolkit` dependencies into ComfyUI's venv or vice versa.

---

## 1. Inspect What Already Exists on This PC

Before downloading anything large, inspect and report:
1. OS (`Windows` vs `WSL2 Ubuntu`) and GPU (`nvidia-smi`).
2. Existing ComfyUI installation path, its `models/` subdirectories (`checkpoints/`, `unet/`, `loras/`, `vae/`, `clip/`, `controlnet/`, `ultralytics/`), and `custom_nodes/`.
3. Existing Python / Conda installations.

---

## 2. Install Studio Backend Dependencies

In the `ComfyUI_mixedwith_LoRA` repo root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# WSL2 / bash:        source .venv/bin/activate
pip install -e ".[dev]"
```

Optional (only if using local `Florence-2` auto-captioning in Dataset tab):
```bash
# Install PyTorch cu128 + transformers into .venv if Florence-2 will run inside Studio
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate timm einops
```

Verify Studio tests pass:
```bash
pytest -v
```

---

## 3. Install Isolated LoRA Trainer (`ostris/ai-toolkit`)

If `ai-toolkit` is not already installed on this PC:

```bash
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit
git submodule update --init --recursive
python -m venv venv
# Activate venv, then install CUDA 12.8 PyTorch FIRST:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Record the exact absolute paths of:
- `trainers.ai_toolkit.python_executable` (e.g. `D:\AI\ai-toolkit\venv\Scripts\python.exe` or `/home/user/ai-toolkit/venv/bin/python`)
- `trainers.ai_toolkit.repo_path`

---

## 4. Verify ComfyUI Models & Custom Nodes

Check ComfyUI against the 3 workflow templates in `workflows/`:

1. **Base Models (`workflows/flux_fp8_lora_basic.json` & `workflows/sdxl_lora_basic.json`)**:
   - Flux FP8: `unet/flux1-dev-fp8.safetensors`, `clip/t5xxl_fp8_e4m3fn.safetensors`, `clip/clip_l.safetensors`, `vae/ae.safetensors`
   - SDXL: `checkpoints/sd_xl_base_1.0.safetensors`
   *(If equivalent models already exist under slightly different filenames, note them so `workflows/*.json` can be updated rather than re-downloading.)*

2. **Portrait Refine Workflow (`workflows/flux_portrait_refine.json`)**:
   - Custom Node: `ComfyUI-Impact-Pack` (provides `FaceDetailer` & `UltralyticsDetectorProvider`)
   - Face detector model: `models/ultralytics/bbox/face_yolov8m.pt`
   - ControlNet: Flux OpenPose ControlNet in `models/controlnet/` (e.g., `flux-controlnet-openpose.safetensors`)

---

## 5. Update Local `config.yaml` (Desktop PC Only)

Update `config.yaml` on this machine with the real paths:
- `comfyui.base_url`: `"http://127.0.0.1:8188"`
- `comfyui.loras_dir`: `"<ComfyUI_PATH>/models/loras"`
- `comfyui.mock_mode`: `false`
- `trainers.default_backend`: `"ai_toolkit"`
- `trainers.ai_toolkit.python_executable`: `"<ai-toolkit venv python>"`
- `trainers.ai_toolkit.repo_path`: `"<ai-toolkit repo path>"`

---

## 6. Start & Verify

1. Ensure ComfyUI is running (`--listen 0.0.0.0 --port 8188`).
2. Start Studio:
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
3. Fetch the live ComfyUI environment snapshot:
   ```bash
   curl http://127.0.0.1:8000/api/system/comfy-env
   ```
   This saves `data/comfyui_env_snapshot.json` with all detected models and nodes.
