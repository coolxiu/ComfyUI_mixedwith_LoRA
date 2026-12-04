from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from backend.core.config import AppConfig
from backend.core.gpu_lock import ComfyVRAMController, SingleGPULock
from backend.db.database import Database
from backend.db.models import TrainingJobCreate, TrainingJobOut
from backend.services.dataset_service import DatasetService
from backend.services.lora_sync import LoRASyncService
from backend.services.trainer.ai_toolkit import AiToolkitTrainer
from backend.services.trainer.base import BaseTrainer, TrainSpec
from backend.services.trainer.kohya import KohyaTrainer
from backend.services.trainer.mock_trainer import MockTrainer


def terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Terminate subprocess and all child GPU processes across POSIX and Windows."""
    if proc.returncode is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception:
            proc.terminate()


class TrainerRunner:
    def __init__(
        self,
        cfg: AppConfig,
        db: Database,
        gpu_lock: SingleGPULock,
        dataset_service: DatasetService,
        lora_sync: LoRASyncService,
        comfy_controller: Optional[ComfyVRAMController] = None,
        data_dir: Optional[Path] = None,
        presets_dir: Optional[Path] = None,
        mock_tick_sleep: float = 0.15,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.gpu_lock = gpu_lock
        self.dataset_service = dataset_service
        self.lora_sync = lora_sync
        self.comfy_controller = comfy_controller
        self.data_dir = Path(data_dir or cfg.resolve_path(cfg.storage.data_dir))
        self.presets_dir = Path(presets_dir or cfg.resolve_path(cfg.storage.presets_dir))
        self.runs_dir = self.data_dir / "training_runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.mock_tick_sleep = mock_tick_sleep

        self._active_procs: Dict[str, asyncio.subprocess.Process] = {}
        self._active_tasks: Dict[str, asyncio.Task] = {}
        self._cancelled_jobs: set = set()

    def list_presets(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if not self.presets_dir.exists():
            return results
        for p in sorted(self.presets_dir.glob("*.yaml")):
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            data.setdefault("name", p.stem)
            results.append(data)
        return results

    def _load_preset(self, preset_name: str) -> Dict[str, Any]:
        p = self.presets_dir / f"{preset_name}.yaml"
        if p.exists():
            return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return {}

    def _get_adapter(self, backend: str) -> BaseTrainer:
        if backend == "mock":
            return MockTrainer(tick_sleep=self.mock_tick_sleep)
        if backend == "ai_toolkit":
            return AiToolkitTrainer(self.cfg.trainers.ai_toolkit)
        if backend == "kohya":
            return KohyaTrainer(self.cfg.trainers.kohya)
        raise ValueError(f"Unsupported trainer backend: {backend}")

    def _row_to_out(self, row: Dict[str, Any]) -> TrainingJobOut:
        progress = row["progress"]
        phase = "准备中"
        error_message = row["error_message"]
        if row["trainer_backend"] == "ai_toolkit" and row["status"] != "completed":
            # Repair legacy percentages derived from loading/cache bars on read.
            progress = 0
            log_path = Path(row["log_path"])
            if log_path.is_file():
                adapter = self._get_adapter("ai_toolkit")
                steps = json.loads(row.get("params_json") or "{}").get("steps", 0)
                with log_path.open(encoding="utf-8", errors="replace") as stream:
                    for line in stream:
                        for marker, label in (
                            ("Loading", "加载模型"),
                            ("Quantizing", "量化模型"),
                            ("Caching latents", "图像缓存"),
                            ("Caching text", "文本缓存"),
                            ("Encoding text cache", "文本缓存"),
                        ):
                            if marker in line:
                                phase = label
                        if "CUDA out of memory" in line:
                            error_message = f"显存不足（{phase}阶段），详见训练日志。"
                        value = adapter.parse_progress(line, steps)
                        if value is not None:
                            progress = value
                            phase = "训练中"
        return TrainingJobOut(
            id=row["id"],
            dataset_id=row["dataset_id"],
            name=row["name"],
            trainer_backend=row["trainer_backend"],
            base_model=row["base_model"],
            preset_name=row["preset_name"],
            params=json.loads(row.get("params_json") or "{}"),
            status=row["status"],
            progress=progress,
            phase="已完成" if row["status"] == "completed" else phase,
            log_path=row["log_path"],
            output_lora_path=row["output_lora_path"],
            error_message=error_message,
            created_at=row["created_at"],
            finished_at=row["finished_at"],
        )

    def list_jobs(self) -> List[TrainingJobOut]:
        rows = self.db.fetchall("SELECT * FROM training_jobs ORDER BY created_at DESC")
        return [self._row_to_out(r) for r in rows]

    def get_job(self, job_id: str) -> Optional[TrainingJobOut]:
        row = self.db.fetchone("SELECT * FROM training_jobs WHERE id = ?", (job_id,))
        return self._row_to_out(row) if row else None

    async def start_job(self, payload: TrainingJobCreate) -> TrainingJobOut:
        ds = self.dataset_service.get_dataset(payload.dataset_id)
        if not ds:
            raise KeyError(f"Dataset not found: {payload.dataset_id}")

        adapter = self._get_adapter(payload.trainer_backend)
        preset = self._load_preset(payload.preset_name)

        job_id = f"train_{uuid.uuid4().hex[:10]}"
        run_dir = (self.runs_dir / job_id).resolve()
        output_dir = run_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "train.log"

        effective_resolution = int(payload.resolution or preset.get("resolution", 1024))
        spec = TrainSpec(
            job_id=job_id,
            job_name=payload.name,
            dataset_dir=Path(ds.dir_path),
            output_dir=output_dir,
            base_model=payload.base_model,
            base_model_family=ds.base_model_family,
            trigger_word=ds.trigger_word,
            steps=payload.steps,
            learning_rate=payload.learning_rate,
            lora_rank=payload.lora_rank,
            resolution=effective_resolution,
            preset=preset,
        )

        # Validate & prepare config BEFORE acquiring GPU lock
        config_path = adapter.prepare_config(spec, run_dir)
        cmd = adapter.build_command(config_path, spec)

        # Acquire single-GPU lock (checks external ComfyUI /queue & calls /free if live)
        controller = None if self.cfg.comfyui.mock_mode else self.comfy_controller
        await self.gpu_lock.acquire("training", job_id, comfy_controller=controller)

        now = datetime.now(timezone.utc).isoformat()
        params_json = json.dumps(
            {
                "steps": payload.steps,
                "learning_rate": payload.learning_rate,
                "lora_rank": payload.lora_rank,
                "resolution": effective_resolution,
            }
        )
        self.db.execute(
            """
            INSERT INTO training_jobs (
                id, dataset_id, name, trainer_backend, base_model, preset_name,
                params_json, status, progress, log_path, output_lora_path, error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                ds.id,
                payload.name,
                payload.trainer_backend,
                payload.base_model,
                payload.preset_name,
                params_json,
                "running",
                0,
                str(log_path),
                "",
                "",
                now,
            ),
        )

        task = asyncio.create_task(
            self._run_subprocess(job_id, cmd, adapter, spec, log_path, ds.base_model_family, ds.trigger_word)
        )
        self._active_tasks[job_id] = task
        return self.get_job(job_id)  # type: ignore[return-value]

    async def _run_subprocess(
        self,
        job_id: str,
        cmd: List[str],
        adapter: BaseTrainer,
        spec: TrainSpec,
        log_path: Path,
        base_model_family: str,
        trigger_word: str,
    ) -> None:
        try:
            if job_id in self._cancelled_jobs:
                finished = datetime.now(timezone.utc).isoformat()
                self.db.execute(
                    "UPDATE training_jobs SET status = ?, finished_at = ? WHERE id = ?",
                    ("cancelled", finished, job_id),
                )
                return

            kwargs: Dict[str, Any] = {
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.STDOUT,
                "env": {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONFAULTHANDLER": "1"},
            }
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                kwargs["start_new_session"] = True

            proc = await asyncio.create_subprocess_exec(*cmd, **kwargs)
            self._active_procs[job_id] = proc
            if job_id in self._cancelled_jobs:
                terminate_process_tree(proc)

            with log_path.open("w", encoding="utf-8") as log_f:
                def record(message: str) -> None:
                    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
                    log_f.write(f"[{stamp}] {message.rstrip()}\n")
                    log_f.flush()

                record(f"[START] job={job_id} pid={proc.pid} backend={adapter.name}")
                record(f"[COMMAND] {subprocess.list2cmdline(cmd)}")
                record(f"[PARAMS] model={spec.base_model} resolution={spec.resolution} rank={spec.lora_rank} lr={spec.learning_rate} steps={spec.steps}")
                record("[INFO] Model loading, quantization and cache preparation precede training steps; silence does not prove compilation or progress.")
                assert proc.stdout is not None
                started = last_output = time.monotonic()
                pending = b""
                read_task = asyncio.create_task(proc.stdout.read(4096))
                try:
                    while True:
                        done, _ = await asyncio.wait({read_task}, timeout=30)
                        if not done:
                            record(f"[HEARTBEAT] pid={proc.pid} elapsed={time.monotonic()-started:.0f}s no_output={time.monotonic()-last_output:.0f}s; waiting for trainer output, not evidence of step progress")
                            continue
                        chunk = read_task.result()
                        last_output = time.monotonic()
                        pending += chunk.replace(b"\r", b"\n")
                        lines = pending.split(b"\n")
                        pending = lines.pop()
                        if not chunk and pending:
                            lines.append(pending)
                            pending = b""
                        for raw_line in lines:
                            line = raw_line.decode("utf-8", errors="replace")
                            if not line.strip():
                                continue
                            record(line)
                            prog = adapter.parse_progress(line, spec.steps)
                            if prog is not None:
                                self.db.execute("UPDATE training_jobs SET progress = ? WHERE id = ?", (prog, job_id))
                        if not chunk:
                            break
                        read_task = asyncio.create_task(proc.stdout.read(4096))
                finally:
                    if not read_task.done():
                        read_task.cancel()
                        await asyncio.gather(read_task, return_exceptions=True)

            ret = await proc.wait()
            with log_path.open("a", encoding="utf-8") as log_f:
                log_f.write(f"[{datetime.now().astimezone().isoformat()}] [EXIT] code={ret} cancelled={job_id in self._cancelled_jobs}\n")
            finished = datetime.now(timezone.utc).isoformat()

            if job_id in self._cancelled_jobs:
                self.db.execute(
                    "UPDATE training_jobs SET status = ?, finished_at = ? WHERE id = ?",
                    ("cancelled", finished, job_id),
                )
            elif ret == 0:
                expected_lora = adapter.expected_output_lora(spec)
                if not expected_lora.exists():
                    found = list(spec.output_dir.rglob("*.safetensors"))
                    expected_lora = found[0] if found else expected_lora

                if expected_lora.exists():
                    lora = self.lora_sync.register_and_sync(
                        source_path=expected_lora,
                        name=spec.job_name,
                        base_model_family=base_model_family,
                        trigger_word=trigger_word,
                        training_job_id=job_id,
                    )
                    self.db.execute(
                        """
                        UPDATE training_jobs
                        SET status = ?, progress = 100, output_lora_path = ?, finished_at = ?
                        WHERE id = ?
                        """,
                        ("completed", lora.synced_comfy_path, finished, job_id),
                    )
                else:
                    self.db.execute(
                        """
                        UPDATE training_jobs
                        SET status = ?, error_message = ?, finished_at = ?
                        WHERE id = ?
                        """,
                        ("failed", "Training exited 0 but no .safetensors file was produced.", finished, job_id),
                    )
            else:
                self.db.execute(
                    """
                    UPDATE training_jobs
                    SET status = ?, error_message = ?, finished_at = ?
                    WHERE id = ?
                    """,
                    ("failed", f"Trainer exited with code {ret}", finished, job_id),
                )
        except Exception as exc:
            with log_path.open("a", encoding="utf-8") as log_f:
                log_f.write(f"[RUNNER ERROR]\n{traceback.format_exc()}\n")
            proc = self._active_procs.get(job_id)
            if proc and proc.returncode is None:
                terminate_process_tree(proc)
            finished = datetime.now(timezone.utc).isoformat()
            self.db.execute(
                """
                UPDATE training_jobs
                SET status = ?, error_message = ?, finished_at = ?
                WHERE id = ?
                """,
                ("failed", str(exc), finished, job_id),
            )
        finally:
            self._active_procs.pop(job_id, None)
            self._active_tasks.pop(job_id, None)
            self._cancelled_jobs.discard(job_id)
            await self.gpu_lock.release(job_id)

    async def cancel_job(self, job_id: str) -> bool:
        task = self._active_tasks.get(job_id)
        proc = self._active_procs.get(job_id)
        if not task and not proc:
            return False
        self._cancelled_jobs.add(job_id)
        if proc:
            terminate_process_tree(proc)
        if task:
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except asyncio.TimeoutError:
                pass
        return True

    async def wait_for_job(self, job_id: str, timeout: float = 15.0) -> Optional[TrainingJobOut]:
        task = self._active_tasks.get(job_id)
        if task:
            await asyncio.wait_for(task, timeout=timeout)
        return self.get_job(job_id)

    def delete_job(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if not job:
            return False
        if job.status == "running" or job_id in self._active_tasks:
            raise RuntimeError("Cannot delete a running training job; cancel it first.")
        run_dir = (self.runs_dir / job_id).resolve()
        if run_dir.exists() and run_dir.is_dir():
            shutil.rmtree(run_dir, ignore_errors=True)
        self.db.execute("DELETE FROM training_jobs WHERE id = ?", (job_id,))
        return True
