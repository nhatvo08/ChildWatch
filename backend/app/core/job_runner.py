"""Non-blocking subprocess job runner for Training Studio (Windows & Linux safe).

Executes allowlisted scripts inside training/scripts/ using sys.executable
(never shell=True), captures rolling tail logs, parses structured epoch
metrics, and supports clean job termination.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import psutil

from backend.app.core.models import (
    ComputeDevice,
    EpochMetric,
    JobStatus,
    TrainingJobStatusResponse,
    TrainingJobType,
)

JOB_ID_RE = re.compile(r"^job-[a-f0-9]{12}$")
EPOCH_JSON_PREFIX = "EPOCH_METRIC "
EPOCH_REGEX = re.compile(
    r"epoch\s*[:=]?\s*(\d+)\s*(?:/\s*(\d+))?.*?"
    r"(?:train_loss|loss)\s*[:=]\s*([0-9.]+)"
    r"(?:.*?val_loss\s*[:=]\s*([0-9.]+))?"
    r"(?:.*?val_f1\s*[:=]\s*([0-9.]+))?",
    re.IGNORECASE,
)

ALLOWED_JOB_SCRIPTS: dict[TrainingJobType, str] = {
    "download_dataset": "training/scripts/download_all.py",
    "extract_pose": "training/scripts/extract_pose_cache.py",
    "train_2a_dyadgcn": "training/scripts/train_2a_dyadgcn.py",
    "train_2b_videomae_small": "training/scripts/train_2b_videomae_small.py",
    "train_fusion": "training/scripts/train_fusion.py",
    "export_onnx": "training/scripts/export_jetson_onnx.py",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class _JobState:
    job_id: str
    job_type: TrainingJobType
    cmd: list[str]
    total_epochs: int = 1
    status: JobStatus = "queued"
    created_at_utc: str = field(default_factory=utc_now_iso)
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    progress: float = 0.0
    epoch_metrics: list[EpochMetric] = field(default_factory=list)
    tail_logs: deque[str] = field(default_factory=lambda: deque(maxlen=120))
    checkpoint_path: str | None = None
    exit_code: int | None = None
    process: subprocess.Popen[str] | None = None
    stop_requested: bool = False


class TrainingJobRunner:
    """Thread-safe manager for background training & dataset subprocesses."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self._lock = threading.Lock()
        self._jobs: dict[str, _JobState] = {}

    def _build_env(self) -> dict[str, str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(
                (
                    "CHILDWATCH_ADMIN_",
                    "CHILDWATCH_NTFY_",
                    "CHILDWATCH_TELEGRAM_",
                    "CHILDWATCH_AUTH_",
                    "CHILDWATCH_WEBHOOK_",
                    "MTX_PATHS_",
                )
            )
        }
        cache = self.repo_root / ".cache"
        env["HF_HOME"] = str(cache / "huggingface")
        env["TORCH_HOME"] = str(cache / "torch")
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def _resolve_script(self, job_type: TrainingJobType) -> Path:
        rel = ALLOWED_JOB_SCRIPTS.get(job_type)
        if not rel:
            raise ValueError(f"Unsupported job_type: {job_type}")
        script = (self.repo_root / rel).resolve()
        if not script.is_relative_to(self.repo_root):
            raise ValueError("Invalid script path.")
        if not script.is_file():
            raise FileNotFoundError(f"Training script not implemented yet: {rel}")
        return script

    def _has_active_job(self) -> str | None:
        with self._lock:
            for jid, st in self._jobs.items():
                if st.status in ("queued", "running"):
                    return jid
        return None

    def start_dataset_pull(
        self,
        dataset_ids: list[str],
        limit_per_class: int | None = None,
    ) -> _JobState:
        active_id = self._has_active_job()
        if active_id is not None:
            raise RuntimeError(f"Đang có tiến trình khác chạy ({active_id}). Vui lòng chờ hoặc bấm Dừng.")
        script = self._resolve_script("download_dataset")
        cmd = [sys.executable, str(script), "--datasets", ",".join(dataset_ids), "--skip-weights"]
        if limit_per_class is not None:
            cmd.extend(["--limit-per-class", str(int(limit_per_class))])
        return self._spawn_job("download_dataset", cmd, total_epochs=1)

    def start_training_job(
        self,
        job_type: TrainingJobType,
        epochs: int = 15,
        batch_size: int = 4,
        lr: float = 1e-4,
        device: ComputeDevice = "auto",
    ) -> _JobState:
        active_id = self._has_active_job()
        if active_id is not None:
            raise RuntimeError(f"Đang có tiến trình khác chạy ({active_id}). Vui lòng chờ hoặc bấm Dừng.")
        script = self._resolve_script(job_type)
        cmd = [sys.executable, str(script)]
        if job_type == "train_2a_dyadgcn":
            cmd.extend(
                [
                    "--epochs",
                    str(int(epochs)),
                    "--batch-size",
                    str(int(batch_size)),
                    "--lr",
                    f"{float(lr):.8g}",
                    "--device",
                    device,
                ]
            )
        elif job_type == "train_2b_videomae_small":
            cmd.extend(
                [
                    "--epochs",
                    str(int(epochs)),
                    "--batch-size",
                    str(int(batch_size)),
                    "--lr",
                    f"{float(lr):.8g}",
                    "--device",
                    device,
                    "--resume",
                ]
            )
        elif job_type == "extract_pose":
            cmd.extend(["--batch-size", str(int(batch_size)), "--device", device])
        elif job_type in ("train_fusion", "export_onnx"):
            cmd.extend(["--device", device])
        return self._spawn_job(job_type, cmd, total_epochs=max(1, int(epochs)))

    def _spawn_job(self, job_type: TrainingJobType, cmd: list[str], total_epochs: int) -> _JobState:
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        state = _JobState(
            job_id=job_id,
            job_type=job_type,
            cmd=cmd,
            total_epochs=total_epochs,
            status="queued",
        )
        script_display = Path(cmd[1]).name if len(cmd) > 1 else job_type
        state.tail_logs.append(f"[START] Khởi chạy {job_type} ({script_display})...")
        with self._lock:
            self._jobs[job_id] = state

        thread = threading.Thread(
            target=self._run_subprocess,
            args=(state,),
            name=f"train-{job_id}",
            daemon=True,
        )
        thread.start()
        return state

    def _parse_line(self, state: _JobState, line: str) -> None:
        cleaned = line.rstrip()
        if not cleaned:
            return
        with self._lock:
            state.tail_logs.append(cleaned)

        if cleaned.startswith(EPOCH_JSON_PREFIX):
            raw_json = cleaned[len(EPOCH_JSON_PREFIX) :].strip()
            try:
                data = json.loads(raw_json)
                metric = EpochMetric.model_validate(data)
                with self._lock:
                    state.epoch_metrics.append(metric)
                    state.progress = min(
                        0.99,
                        float(metric.epoch) / float(max(1, state.total_epochs)),
                    )
            except Exception:
                pass
        else:
            m = EPOCH_REGEX.search(cleaned)
            if m:
                ep = int(m.group(1))
                tot = int(m.group(2)) if m.group(2) else state.total_epochs
                metric = EpochMetric(
                    epoch=ep,
                    train_loss=float(m.group(3)) if m.group(3) else None,
                    val_loss=float(m.group(4)) if m.group(4) else None,
                    val_f1=float(m.group(5)) if m.group(5) else None,
                )
                with self._lock:
                    state.epoch_metrics.append(metric)
                    state.progress = min(0.99, float(ep) / float(max(1, tot)))

        if "CHECKPOINT_SAVED:" in cleaned:
            ckpt = cleaned.split("CHECKPOINT_SAVED:", 1)[1].strip()
            with self._lock:
                state.checkpoint_path = ckpt

    def _run_subprocess(self, state: _JobState) -> None:
        with self._lock:
            state.status = "running"
            state.started_at_utc = utc_now_iso()

        try:
            proc = subprocess.Popen(
                state.cmd,
                cwd=str(self.repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=self._build_env(),
            )
            with self._lock:
                state.process = proc

            assert proc.stdout is not None
            for line in proc.stdout:
                self._parse_line(state, line)

            exit_code = proc.wait()
            with self._lock:
                state.exit_code = int(exit_code)
                state.finished_at_utc = utc_now_iso()
                if state.stop_requested:
                    state.status = "stopped"
                    state.tail_logs.append("[STOP] Tiến trình đã dừng theo yêu cầu.")
                elif exit_code == 0:
                    state.status = "completed"
                    state.progress = 1.0
                    state.tail_logs.append("[DONE] Tiến trình hoàn tất (exit code 0).")
                else:
                    state.status = "failed"
                    state.tail_logs.append(f"[ERROR] Tiến trình kết thúc với mã lỗi {exit_code}.")
        except Exception as exc:
            with self._lock:
                state.tail_logs.append(f"[RUNNER ERROR] {exc}")
                state.status = "failed"
                state.exit_code = -1
                state.finished_at_utc = utc_now_iso()

    def _to_response(self, state: _JobState) -> TrainingJobStatusResponse:
        return TrainingJobStatusResponse(
            job_id=state.job_id,
            job_type=state.job_type,
            status=state.status,
            created_at_utc=state.created_at_utc,
            started_at_utc=state.started_at_utc,
            finished_at_utc=state.finished_at_utc,
            progress=round(float(state.progress), 4),
            epoch_metrics=list(state.epoch_metrics),
            tail_logs=list(state.tail_logs),
            checkpoint_path=state.checkpoint_path,
            exit_code=state.exit_code,
        )

    def get_job(self, job_id: str) -> TrainingJobStatusResponse | None:
        if not JOB_ID_RE.match(job_id):
            return None
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return None
            return self._to_response(state)

    def list_jobs(self, limit: int = 10) -> list[TrainingJobStatusResponse]:
        with self._lock:
            states = list(reversed(list(self._jobs.values())))[: max(1, int(limit))]
            return [self._to_response(st) for st in states]

    def stop_job(self, job_id: str) -> TrainingJobStatusResponse | None:
        if not JOB_ID_RE.match(job_id):
            return None
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return None
            state.stop_requested = True
            state.tail_logs.append("[STOP] Đang gửi tín hiệu dừng tiến trình...")
            proc = state.process
        if proc is not None and proc.poll() is None:
            # Cleanly terminate child workers (e.g. PyTorch DataLoader workers on Windows) too
            try:
                parent = psutil.Process(proc.pid)
                for child in parent.children(recursive=True):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                pass
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    parent = psutil.Process(proc.pid)
                    for child in parent.children(recursive=True):
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                except psutil.NoSuchProcess:
                    pass
                proc.kill()
        with self._lock:
            if state.status in ("queued", "running"):
                state.status = "stopped"
                state.finished_at_utc = utc_now_iso()
        return self.get_job(job_id)

    def stop_all(self) -> None:
        with self._lock:
            ids = list(self._jobs.keys())
        for jid in ids:
            self.stop_job(jid)
