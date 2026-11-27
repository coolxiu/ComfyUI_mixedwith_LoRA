# ComfyUI + LoRA Studio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a personal, single-GPU (RTX 5080 16GB) ComfyUI + LoRA fine-tuning studio with a FastAPI orchestrator, single-GPU VRAM lock, pluggable trainer adapters (`mock`, `ai_toolkit`, `kohya`), ComfyUI workflow template runner with Strength Sweep, and a zero-build dark-mode web console.

**Architecture:** FastAPI serves both the REST/SSE API and a static vanilla HTML/CSS/JS console (`0.0.0.0:8000`). SQLite stores datasets, training jobs, LoRAs, and generation jobs. An in-process `SingleGPULock` enforces mutual exclusion between training and generation, checking ComfyUI `/queue` and calling `POST /free` before training. External trainers run as isolated subprocesses with cross-platform process-tree termination. Built-in `mock_mode` allows full end-to-end development and testing on macOS without a GPU.

**Tech Stack:** Python 3.9+ (compatible with macOS 3.9.6 and Windows/WSL2 3.11+), FastAPI, Uvicorn, Pydantic v2, SQLite (`sqlite3`), PyYAML, httpx, Pillow, pytest, vanilla HTML/CSS/JS.

**Spec:** `docs/superpowers/specs/2026-11-27-comfyui-lora-studio-design.md`

## Global Constraints

- Single RTX 5080 (16GB VRAM) target: never allow concurrent training and generation jobs.
- Python 3.9+ compatible syntax (`from __future__ import annotations`, `Optional`/`List`/`Dict` in Pydantic models).
- Cross-platform subprocess tree termination (POSIX `start_new_session=True` + `os.killpg`; Windows `CREATE_NEW_PROCESS_GROUP` + `taskkill /T /F`).
- Default `comfyui.lora_sync_mode: copy`, default `server.host: 0.0.0.0`, default `comfyui.mock_mode: true`.
- Zero Node.js build step for `frontend/`.

## Review Focus

- **Path traversal in dataset/template/image filenames**: Reject `..` or `/` in user-supplied filenames with `400 Bad Request`.
- **ComfyUI unreachable vs. busy during training start**: Unreachable logs warning and proceeds; busy (`queue_running` non-empty) rejects with `409 Conflict`; idle calls `/free` and proceeds.
- **JSON placeholder substitution with quotes/newlines in prompts**: Substitute placeholders on parsed JSON string values (not raw string `.replace()`) so quotes/newlines never break JSON syntax.
- **GPU lock leak on trainer/generator exception or cancellation**: Always release the GPU lock in `finally:` blocks and mark job status accurately (`failed`/`cancelled`).
- **Invalid/corrupt template JSON upload**: Return `400 Bad Request` with clear error message without writing broken files to `workflows/`.

---

### Task 1: Project Scaffolding, Config Loader, and SQLite Database

**Files:**
- Create: `pyproject.toml`, `config.yaml`, `.gitignore`
- Create: `backend/__init__.py`, `backend/core/__init__.py`, `backend/core/config.py`
- Create: `backend/db/__init__.py`, `backend/db/database.py`, `backend/db/models.py`
- Test: `tests/test_config_and_db.py`

**Interfaces:**
- Produces:
  - `AppConfig` & `load_config(path: Optional[Path] = None) -> AppConfig` in `backend/core/config.py`
  - `Database(db_path: Path)` with `init_db()`, `execute()`, `fetchone()`, `fetchall()` in `backend/db/database.py`
  - Pydantic schemas for Dataset, TrainingJob, LoRA, GenerationJob in `backend/db/models.py`

- [ ] **Step 1: Initialize git repo, `.gitignore`, `pyproject.toml`, and `config.yaml`**
- [ ] **Step 2: Write failing tests in `tests/test_config_and_db.py` verifying YAML config defaults, env override, and SQLite schema creation**
- [ ] **Step 3: Implement `backend/core/config.py`, `backend/db/database.py`, `backend/db/models.py`**
- [ ] **Step 4: Run `pytest tests/test_config_and_db.py -v` and verify PASS**

---

### Task 2: Single-GPU Lock & ComfyUI Pre-training Guard

**Files:**
- Create: `backend/core/gpu_lock.py`
- Test: `tests/test_gpu_lock.py`

**Interfaces:**
- Produces:
  - `GPUStatus` (`status`, `active_job_id`, `started_at`)
  - `GPUBusyError(Exception)`
  - `SingleGPULock` with `async def acquire(mode: str, job_id: str, comfy_checker=None)`, `release(job_id: str)`, `get_status() -> GPUStatus`

- [ ] **Step 1: Write failing tests in `tests/test_gpu_lock.py` covering concurrent acquisition (`GPUBusyError`), ComfyUI busy (`GPUBusyError`), ComfyUI unreachable (proceeds with warning), ComfyUI idle (calls `free_memory`), and release on error**
- [ ] **Step 2: Implement `backend/core/gpu_lock.py`**
- [ ] **Step 3: Run `pytest tests/test_gpu_lock.py -v` and verify PASS**

---

### Task 3: Dataset & Caption Management Service + API

**Files:**
- Create: `backend/services/__init__.py`, `backend/services/dataset_service.py`
- Create: `backend/api/__init__.py`, `backend/api/datasets.py`
- Test: `tests/test_datasets.py`

**Interfaces:**
- Consumes: `Database`, `AppConfig`
- Produces:
  - `DatasetService(db, data_dir)` with `create_dataset`, `list_datasets`, `get_dataset`, `delete_dataset`, `add_image`, `list_images`, `update_caption`, `apply_trigger_word`
  - FastAPI router `router` in `backend/api/datasets.py`

- [ ] **Step 1: Write failing tests in `tests/test_datasets.py` (CRUD, image upload + auto `.txt` caption, caption edit, batch trigger word prepend, path traversal rejection)**
- [ ] **Step 2: Implement `backend/services/dataset_service.py` and `backend/api/datasets.py`**
- [ ] **Step 3: Run `pytest tests/test_datasets.py -v` and verify PASS**

---

### Task 4: Trainer Adapters, LoRA Sync Service, Presets & Training/LoRA APIs

**Files:**
- Create: `presets/sdxl_16gb.yaml`, `presets/flux_fp8_16gb.yaml`
- Create: `backend/services/trainer/__init__.py`, `backend/services/trainer/base.py`, `backend/services/trainer/mock_trainer.py`, `backend/services/trainer/ai_toolkit.py`, `backend/services/trainer/kohya.py`, `backend/services/trainer/runner.py`
- Create: `backend/services/lora_sync.py`
- Create: `backend/api/training.py`, `backend/api/loras.py`
- Test: `tests/test_training_and_sync.py`

**Interfaces:**
- Consumes: `Database`, `AppConfig`, `SingleGPULock`, `DatasetService`
- Produces:
  - `TrainerRunner` (starts/cancels background training subprocesses, streams logs, triggers `LoRASyncService` on completion, releases GPU lock in `finally`)
  - `LoRASyncService` (`sync_lora`, `scan_comfy_loras`, `list_loras`, `delete_lora`)
  - FastAPI routers in `backend/api/training.py` and `backend/api/loras.py`

- [ ] **Step 1: Create `presets/sdxl_16gb.yaml` and `presets/flux_fp8_16gb.yaml`**
- [ ] **Step 2: Write failing tests in `tests/test_training_and_sync.py` (mock training end-to-end + auto-sync + DB registration, job cancellation releasing lock, `ai_toolkit` YAML rendering, `kohya` CLI command generation)**
- [ ] **Step 3: Implement trainer adapters, runner, `lora_sync.py`, and API routers**
- [ ] **Step 4: Run `pytest tests/test_training_and_sync.py -v` and verify PASS**

---

### Task 5: ComfyUI Client, Workflow Templates & Generation/System APIs

**Files:**
- Create: `workflows/sdxl_lora_basic.json`, `workflows/flux_fp8_lora_basic.json`
- Create: `backend/services/comfy_client.py`
- Create: `backend/api/generation.py`, `backend/api/system.py`
- Test: `tests/test_generation.py`

**Interfaces:**
- Consumes: `Database`, `AppConfig`, `SingleGPULock`
- Produces:
  - `ComfyUIClient` (`check_health`, `get_queue`, `free_memory`, `list_templates`, `save_template`, `render_workflow`, `generate`, `generate_strength_sweep`)
  - FastAPI routers in `backend/api/generation.py` and `backend/api/system.py`

- [ ] **Step 1: Create starter templates `workflows/sdxl_lora_basic.json` and `workflows/flux_fp8_lora_basic.json`**
- [ ] **Step 2: Write failing tests in `tests/test_generation.py` (JSON-safe placeholder substitution with quotes/newlines, mock PNG generation, strength sweep `[0.4, 0.7, 1.0]`, invalid JSON upload rejection)**
- [ ] **Step 3: Implement `backend/services/comfy_client.py`, `backend/api/generation.py`, `backend/api/system.py`**
- [ ] **Step 4: Run `pytest tests/test_generation.py -v` and verify PASS**

---

### Task 6: FastAPI App, Minimal Web Console, Sync Script, README & E2E Tests

**Files:**
- Create: `backend/main.py`
- Create: `frontend/index.html`, `frontend/styles.css`, `frontend/app.js`
- Create: `scripts/sync_to_remote.sh`, `README.md`
- Test: `tests/test_e2e_api.py`

- [ ] **Step 1: Implement `backend/main.py` wiring all routers, static frontend, and output/dataset image serving**
- [ ] **Step 2: Build the dark-mode 4-tab Web Console in `frontend/` (`Datasets`, `LoRA Training`, `LoRA Library`, `Generate & Compare`) with live GPU status bar & SSE log viewer**
- [ ] **Step 3: Add `scripts/sync_to_remote.sh` and `README.md` (with RTX 5080 CUDA 12.8 + Mac-dev/Windows-WSL2 guide)**
- [ ] **Step 4: Write & run `tests/test_e2e_api.py` and full `pytest -v` suite**
