# ComfyUI + LoRA Studio Design Document

**Date:** 2026-11-27
**Target User:** Personal / single-user LoRA experimentation workbench
**Target Hardware:** Single NVIDIA RTX 5080 (16GB VRAM, Blackwell / `sm_120`)

---

## 1. Intent & Why

Training a LoRA and testing it inside ComfyUI is normally a fragmented, manual loop: prepare images and captions in one tool, run a training script in a terminal, manually copy `.safetensors` files into ComfyUI's `models/loras` folder, reload ComfyUI, tweak prompts/strengths, and try to remember which checkpoint came from which dataset and hyperparameters.

**ComfyUI + LoRA Studio** unifies this into a single local workbench forming a closed loop:

```
Prepare Dataset (Images + Captions)
  -> Launch LoRA Training (auto-free ComfyUI VRAM)
  -> Auto-sync .safetensors to ComfyUI & Register Metadata
  -> Run ComfyUI Workflow Templates / Strength Comparison
  -> Evaluate Outputs & Iterate
```

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Closed-loop personal workflow**: Manage datasets, launch/monitor LoRA training jobs, track trained LoRA artifacts with their base model & trigger words, and trigger ComfyUI generation/comparison from one local web UI.
- **Single-GPU VRAM safety**: Enforce a strict single-GPU mutual exclusion lock between training and inference. Before starting any training job, automatically call ComfyUI's `POST /free` endpoint (`{"unload_models": true, "free_memory": true}`) to reclaim VRAM.
- **Environment isolation**: Keep ComfyUI, the orchestrator, and the LoRA trainer in separate processes/environments so RTX 5080 (`sm_120`, CUDA 12.8+, PyTorch 2.6/2.7+) dependencies never collide.
- **Pluggable trainers + zero-GPU dry-run mode**: Support real trainers (`ai-toolkit` and `kohya_ss/sd-scripts`) via a clean adapter interface, plus a built-in `mock` trainer & mock ComfyUI mode so the entire framework can be tested and verified on any machine (e.g., macOS laptop) before running on the 5080 host.
- **16GB VRAM presets out of the box**: Provide sensible starter presets for both **SDXL** (FP16/BF16) and **Flux.1** (FP8 quantized base + gradient checkpointing + 8-bit optimizer).

### Non-Goals
- Multi-user authentication, accounts, RBAC, or billing.
- Multi-GPU / distributed cluster orchestration (Redis, Celery, Kubernetes).
- Rebuilding ComfyUI's visual node-graph editor (users still design/export API-format workflow JSON in ComfyUI and import it as templates).
- Writing raw PyTorch LoRA training loops from scratch (we orchestrate battle-tested external trainers).

### Anti-Goals
- **Embedding training inside ComfyUI custom nodes**: Causes severe Python/CUDA dependency conflicts on RTX 5080 and freezes ComfyUI's execution queue.
- **Silent OOM crashes**: Never allow a training job and a ComfyUI generation job to run concurrently on the same 16GB GPU.

---

## 3. Constraints

- **Hardware**: Single RTX 5080 (16GB VRAM). Cannot hold both a Flux/SDXL inference pipeline and a LoRA training session in VRAM simultaneously.
- **CUDA / PyTorch**: Blackwell (`sm_120`) requires CUDA 12.8+ and PyTorch 2.6/2.7+. External trainer virtual environments must be configurable independently by path.
- **Simplicity & Portability**: Python 3.11+, SQLite for local state, local filesystem for datasets/outputs/LoRAs, and a zero-build static frontend served directly by FastAPI (no Node.js toolchain required to run).

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **A. FastAPI Orchestrator + Isolated Subprocesses + Minimal Web UI** | Local FastAPI service coordinates independent ComfyUI API and trainer subprocesses, with SQLite metadata and a lightweight web console. | Cleanest process/env isolation for RTX 5080; straightforward single-GPU lock; intuitive UI for datasets, logs, and visual comparison. Small amount of web glue code. | **Selected** |
| **B. ComfyUI Custom Nodes** | Wrap LoRA training as nodes inside ComfyUI's canvas. | No context switch, but high risk of dependency conflicts on 5080 and long training jobs block/crash ComfyUI. | Rejected |
| **C. Pure CLI + Scripts** | Python CLI + YAML configs + batch XYZ comparison script. | Fastest to write, zero UI code, but cumbersome for inspecting datasets, monitoring logs, and comparing generated images. | Rejected |

---

## 5. System Architecture

```mermaid
flowchart LR
    UI["Web Console (HTML/JS)"] <-->|HTTP / SSE| API["FastAPI Orchestrator"]
    API <--> DB[("SQLite DB")]
    API --> Lock["Single-GPU Lock"]
    Lock -->|"1. POST /free (unload VRAM)"| Comfy["ComfyUI Server (External)"]
    API <-->|"2. HTTP/WS /prompt, /history, /view"| Comfy
    Lock -->|"3. Spawn Subprocess"| Trainer["Trainer Adapter (mock / ai-toolkit / kohya)"]
    Trainer -->|".safetensors"| Sync["LoRA Sync Service"]
    Sync -->|"copy/symlink"| ComfyLoras["ComfyUI models/loras/"]
```

### Core Components

1. **Configuration (`backend/core/config.py` + `config.yaml`)**
   - `server.host` (default `0.0.0.0` so Mac browsers can access the studio running on a Windows/WSL2 LAN host) and `server.port` (default `8000`)
   - `comfyui.base_url` (default `http://127.0.0.1:8188`; set to `http://<windows-lan-ip>:8188` for Mac-dev + Windows-5080 remote inference)
   - `comfyui.loras_dir` (target directory where trained `.safetensors` are synced)
   - `comfyui.lora_sync_mode` (`copy` | `symlink`, default `copy` for cross-platform Windows/Linux compatibility)
   - `comfyui.mock_mode` (boolean, default `true` in dev so the UI/API work without a live ComfyUI instance)
   - `trainers`: per-backend configuration (`mock`, `ai_toolkit`, `kohya`), each with its own `python_executable` and `repo_path` so users can select a trainer backend per job without editing config.
   - `storage.data_dir` (stores SQLite DB, uploaded datasets, training logs, generated outputs)
   - Helper script `scripts/sync_to_remote.sh` (using `rsync`) + `README.md` guide for the **Mac develop -> Windows/WSL2 5080 run** workflow.

2. **Single-GPU Scheduler / Lock (`backend/core/gpu_lock.py`)**
   - An in-process `asyncio.Lock` wrapped with state tracking (`status`: `idle` | `training` | `generating`, `active_job_id`, `started_at`).
   - **Pre-training ComfyUI check (Design Call)**:
     - If `comfyui.mock_mode` is `false`, check `GET /queue` on ComfyUI before starting training:
       - **ComfyUI unreachable/stopped**: log a warning and proceed (allows offline training when ComfyUI is closed).
       - **ComfyUI has an active running job (`queue_running` non-empty)**: reject with `409 Conflict` so we never silently interrupt a manual ComfyUI run or cause OOM.
       - **ComfyUI is idle**: call `POST /free` (`{"unload_models": true, "free_memory": true}`) to reclaim VRAM, then start training.
   - **Cross-platform process-tree cancellation (Design Call)**:
     - POSIX (Linux/macOS/WSL2): launch trainer subprocess with `start_new_session=True`, cancel via `os.killpg(pgid, SIGTERM)` (fallback `SIGKILL`).
     - Windows: launch with `CREATE_NEW_PROCESS_GROUP`, cancel via `taskkill /T /F /PID <pid>` so child GPU processes spawned by `accelerate` never leak VRAM.
   - When a GPU job is already running in the studio: reject concurrent GPU start requests with `409 Conflict` and a clear UI status message.

3. **SQLite Data Model (`backend/db/`)**
   - `datasets`: `id`, `name`, `trigger_word`, `base_model_family` (`sdxl` | `flux`), `dir_path`, `image_count`, `created_at`
   - `training_jobs`: `id`, `dataset_id`, `name`, `trainer_backend`, `base_model`, `preset_name`, `params_json`, `status` (`pending` | `running` | `completed` | `failed` | `cancelled`), `progress` (0–100), `log_path`, `output_lora_path`, `error_message`, `created_at`, `finished_at`
   - `loras`: `id`, `name`, `filename`, `file_path`, `synced_comfy_path`, `base_model_family`, `trigger_word`, `training_job_id` (nullable for imported LoRAs), `created_at`
   - `generation_jobs`: `id`, `lora_id` (nullable), `template_name`, `prompt`, `negative_prompt`, `lora_strength`, `seed`, `steps`, `status`, `output_images_json`, `comfy_prompt_id`, `created_at`

4. **Dataset Service (`backend/services/dataset_service.py`)**
   - Create dataset folder under `data/datasets/<dataset_id>/`.
   - Upload images (`png`/`jpg`/`webp`), auto-create paired `.txt` caption files.
   - Edit individual captions or batch-prepend the dataset's `trigger_word` to all captions.

5. **Trainer Adapters (`backend/services/trainer/`)**
   - Common interface: `prepare_config(job, dataset) -> Path`, `build_command(config_path) -> list[str]`, `parse_progress(log_line) -> int | None`.
   - `MockTrainer`: Runs a lightweight Python script that emits realistic step/loss logs over ~5 seconds and writes a valid dummy `.safetensors` file (with header metadata) so end-to-end sync and UI flows are testable without a GPU.
   - `AiToolkitTrainer`: Renders an `ai-toolkit` YAML config from `presets/flux_fp8_16gb.yaml` or `presets/sdxl_16gb.yaml` and runs `python run.py <config.yaml>`. Supports both **Flux.1** and **SDXL** on 16GB VRAM.
   - `KohyaTrainer`: Builds `accelerate launch sdxl_train_network.py` command from `presets/sdxl_16gb.yaml`. *(Design Call: v1 supports SDXL on `kohya` and both SDXL + Flux.1 on `ai_toolkit`; Flux on `kohya` can be added later if needed.)*
   - Training UI allows selecting the trainer backend (`mock`, `ai_toolkit`, `kohya`) per job, using the per-backend paths in `config.yaml`.
   - Supports cancelling a running job (terminates entire process tree cross-platform and releases GPU lock).

6. **LoRA Sync & Registry (`backend/services/lora_sync.py`)**
   - When a training job finishes, copies (default, works on both Windows and Linux without admin privileges) or symlinks the resulting `.safetensors` into `comfyui.loras_dir` and inserts a row into `loras`.
   - Also allows scanning/importing existing `.safetensors` files already in `comfyui.loras_dir`.

7. **ComfyUI Client & Workflow Templates (`backend/services/comfy_client.py` + `workflows/`)**
   - Starter API-format workflow JSON templates in `workflows/`:
     - `sdxl_lora_basic.json`
     - `flux_fp8_lora_basic.json`
   - **Template management (Design Call)**: Templates live as `.json` files in `workflows/` with `{{PROMPT}}`, `{{NEGATIVE_PROMPT}}`, `{{LORA_NAME}}`, `{{LORA_STRENGTH}}`, `{{SEED}}`, `{{STEPS}}` placeholders. Users can either drop `.json` files directly into `workflows/` or upload a templated `.json` file via a lightweight upload endpoint/button in the Generate view (which validates JSON syntax and lists detected placeholders).
   - Supports **Strength Sweep** (e.g., generating `[0.4, 0.7, 1.0]` with the same seed) so the user can visually evaluate LoRA strength/overfitting side-by-side.
   - In `mock_mode=true`, generates a labeled placeholder PNG locally (using Pillow) showing the prompt, LoRA name, strength, and seed so the full UI flow works without ComfyUI running.

8. **Minimal Web Console (`frontend/`)**
   - Served at `/` by FastAPI (`StaticFiles`), built with clean vanilla HTML/CSS/JS (no build step).
   - Top status bar: GPU Lock status badge (`Idle` / `Training` / `Generating`) + ComfyUI connection indicator + Mock Mode indicator.
   - 4 views:
     1. **Datasets**: Create dataset, upload images, inline-edit `.txt` captions, batch-apply trigger word.
     2. **LoRA Training**: Select dataset + base model preset (`SDXL 16GB` / `Flux FP8 16GB`), tweak steps/lr/rank, start/cancel job, view live streaming logs & progress bar.
     3. **LoRA Library**: Browse trained & synced LoRAs with base model tag, trigger word, and one-click "Test in Generator".
     4. **Generate & Compare**: Pick workflow template, LoRA, prompt, seed, single strength or strength sweep (`0.4, 0.7, 1.0`), and view output images side-by-side.

---

## 6. Project Directory Layout

```text
comfyui-lora-studio/
├── config.yaml                  # User-editable runtime configuration
├── pyproject.toml               # Python dependencies & pytest config
├── README.md                    # Setup guide (including RTX 5080 CUDA 12.8 notes)
├── backend/
│   ├── main.py                  # FastAPI app entrypoint & static file mount
│   ├── core/
│   │   ├── config.py            # Config loader (YAML + env overrides)
│   │   └── gpu_lock.py          # Single-GPU mutual exclusion & VRAM release
│   ├── db/
│   │   ├── database.py          # SQLite connection & schema init
│   │   └── models.py            # Pydantic schemas & DB helpers
│   ├── services/
│   │   ├── dataset_service.py   # Dataset & caption management
│   │   ├── lora_sync.py         # .safetensors sync & registry
│   │   ├── comfy_client.py      # ComfyUI HTTP/WS client + mock generator
│   │   └── trainer/
│   │       ├── base.py          # Trainer adapter ABC
│   │       ├── mock_trainer.py  # Zero-GPU simulator
│   │       ├── ai_toolkit.py    # ai-toolkit adapter (Flux / SDXL)
│   │       └── kohya.py         # kohya_ss / sd-scripts adapter
│   └── api/
│       ├── system.py            # Health, GPU lock status, config summary
│       ├── datasets.py          # Dataset CRUD & image/caption upload
│       ├── training.py          # Start/cancel training, log streaming (SSE)
│       ├── loras.py             # LoRA list, sync, delete
│       └── generation.py        # Workflow templates, generate, strength sweep
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── presets/
│   ├── sdxl_16gb.yaml
│   └── flux_fp8_16gb.yaml
├── workflows/
│   ├── sdxl_lora_basic.json
│   └── flux_fp8_lora_basic.json
└── tests/
    ├── test_gpu_lock.py
    ├── test_datasets.py
    ├── test_training_mock.py
    └── test_generation_mock.py
```

---

## 7. Decisions Left to the Builder

- Exact SQLite migration/initialization helper style (plain `sqlite3` vs `aiosqlite` — standard `sqlite3` wrapped cleanly or `aiosqlite` are both fine).
- Exact visual styling details of the dark-mode web console as long as all 4 views and GPU status bar are clear and responsive.
- Exact Pillow placeholder image styling in `mock_mode`.
- Internal details of SSE polling interval for log streaming (e.g., 200–500ms).
