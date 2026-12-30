"""Training Studio REST APIs (6 contract routes + optional job stop).

Routes (API_CONTRACT.md endpoints 10-15):
  - GET  /api/v1/training/datasets
  - POST /api/v1/training/datasets/pull
  - POST /api/v1/training/jobs
  - GET  /api/v1/training/jobs/{job_id}
  - GET  /api/v1/training/models
  - POST /api/v1/training/models/activate
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend.app.core.config import RuntimePaths
from backend.app.core.job_runner import TrainingJobRunner
from backend.app.core.models import (
    DatasetInfo,
    DatasetPullRequest,
    DatasetSplitCounts,
    DatasetsListResponse,
    ModelActivateRequest,
    ModelActivateResponse,
    ModelArtifactInfo,
    ModelsListResponse,
    TrainingJobCreatedResponse,
    TrainingJobCreateRequest,
    TrainingJobStatusResponse,
)

router = APIRouter(prefix="/api/v1/training", tags=["training"])

CLEAN_CCTV_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": "rwf2000",
        "name": "RWF-2000 CCTV",
        "source": "HuggingFace: A1mal/RWF-2000-Dataset",
        "role": "Xương sống CCTV đánh nhau / không đánh nhau (~2,000 clip)",
    },
    {
        "id": "airtlab",
        "name": "AIRTLab Playful vs Fight",
        "source": "GitHub: airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos",
        "role": "Đùa giỡn/ôm/khoác vai vs đánh thật (Hard-Negative Mining)",
    },
    {
        "id": "surv_fight",
        "name": "Surveillance Fight",
        "source": "GitHub: sayibet/fight-detection-surv-dataset",
        "role": "Góc giám sát CCTV (~300 clip)",
    },
    {
        "id": "rlvs_clean",
        "name": "RLVS Clean",
        "source": "Kaggle: mohamedmustafa/real-life-violence-situations-dataset",
        "role": "Đời thực chọn lọc (tự bỏ qua sạch nếu thiếu kaggle.json)",
    },
    {
        "id": "unidatapro_cross_test",
        "name": "UniDataPro Cross-Test",
        "source": "HuggingFace: UniDataPro/fight-detection-video",
        "role": "100% giữ riêng làm cross_test ngoài miền",
    },
    {
        "id": "gmdcsa24_fall",
        "name": "GMDCSA-24 Fall",
        "source": "GitHub: ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos",
        "role": "Hiệu chuẩn Kênh F té ngã",
    },
)

ALLOWED_DATASET_IDS: frozenset[str] = frozenset(item["id"] for item in CLEAN_CCTV_CATALOG)


def _paths(request: Request) -> RuntimePaths:
    return request.app.state.paths


def _runner(request: Request) -> TrainingJobRunner:
    return request.app.state.job_runner


def _collect_local_models(paths: RuntimePaths, active_model_id: str | None) -> list[ModelArtifactInfo]:
    artifacts: list[ModelArtifactInfo] = []
    scan_specs: tuple[tuple[Path, str, tuple[str, ...]], ...] = (
        (paths.models_onnx_dir, "onnx", (".onnx",)),
        (paths.models_trt_dir, "trt", (".engine",)),
        (paths.models_checkpoints_dir, "checkpoint", (".pt", ".pth")),
    )
    for folder, kind, suffixes in scan_specs:
        if not folder.is_dir():
            continue
        for item in sorted(folder.iterdir()):
            if item.is_file() and item.suffix.lower() in suffixes:
                rel = str(item.relative_to(paths.repo_root)).replace("\\", "/")
                mid = f"{kind}:{item.name}"
                mtime = datetime.fromtimestamp(item.stat().st_mtime, tz=timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                artifacts.append(
                    ModelArtifactInfo(
                        model_id=mid,
                        name=item.name,
                        kind=kind,  # type: ignore[arg-type]
                        relative_path=rel,
                        size_bytes=item.stat().st_size,
                        modified_utc=mtime,
                        active=(mid == active_model_id),
                    )
                )
    return artifacts


def audit_status(manifest: dict[str, Any]) -> str:
    """Recheck the recorded split identifiers, without decoding or scoring any clips."""
    audit = manifest.get("leakage_audit")
    clips = manifest.get("clips")
    if manifest.get("schema_version") != "2.0" or not isinstance(audit, dict) or not isinstance(clips, list):
        return "unknown"
    keys = ("train_val_stem", "train_test_stem", "val_test_stem", "train_test_sha256",
            "val_test_sha256", "total_leakage")
    if any(type(audit.get(k)) is not int or audit[k] < 0 for k in keys):
        return "unknown"
    if any(audit[k] for k in keys):
        return "overlap"
    counts = {s: 0 for s in ("train", "val", "locked_test")}
    seen = {}
    locked = []
    try:
        for clip in clips:
            split = clip["split"]
            if split in ("fall_calib", "cross_test"):
                continue
            if split not in counts or not re.fullmatch("[0-9a-f]{64}", clip["sha256"]):
                return "unknown"
            counts[split] += 1
            for field in ("source_stem", "sha256"):
                value = clip[field]
                if not isinstance(value, str) or not value.strip():
                    return "unknown"
                if seen.setdefault((field, value), split) != split:
                    return "overlap"
            if split == "locked_test":
                locked.append((clip["relative_path"], clip["sha256"], clip["label"]))
        if any(not n or manifest["split_counts"][s]["total"] != n for s, n in counts.items()):
            return "unknown"
        digest = hashlib.sha256()
        for rel, sha, label in sorted(locked):
            digest.update(f"{rel}|{sha}|{label}\n".encode())
        return "verified" if digest.hexdigest() == manifest.get("locked_test_sha256") else "unknown"
    except (KeyError, TypeError, ValueError):
        return "unknown"


def _count(value: Any) -> int:
    return value if type(value) is int and value >= 0 else 0


@router.get("/datasets", response_model=DatasetsListResponse)
async def list_datasets(request: Request) -> DatasetsListResponse:
    paths = _paths(request)
    manifest_path = paths.datasets_dir / "dataset_manifest.json"
    download_status_path = paths.datasets_dir / "download_status.json"

    manifest: dict[str, Any] = {}
    manifest_present = False
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
                manifest_present = True
        except (ValueError, OSError):
            manifest = {}

    dl_status: dict[str, Any] = {}
    if download_status_path.is_file():
        try:
            raw = json.loads(download_status_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("datasets"), dict):
                dl_status = raw["datasets"]
        except (ValueError, OSError):
            dl_status = {}

    audit = audit_status(manifest)
    stats = manifest.get("audit_stats")
    per_ds = stats.get("per_dataset") if isinstance(stats, dict) else None
    if not isinstance(per_ds, dict):
        per_ds = {}
    results: list[DatasetInfo] = []
    for item in CLEAN_CCTV_CATALOG:
        ds_id = item["id"]
        ds_audit = per_ds.get(ds_id) if isinstance(per_ds.get(ds_id), dict) else {}
        ds_dl = dl_status.get(ds_id) if isinstance(dl_status.get(ds_id), dict) else {}
        splits_raw = ds_audit.get("splits") if isinstance(ds_audit.get("splits"), dict) else {}
        kept = _count(ds_audit.get("kept", ds_dl.get("video_count")))

        if kept > 0 and manifest_present:
            status_str = "audited_ready" if audit == "verified" else "downloaded_unaudited"
        elif ds_dl.get("status"):
            status_str = str(ds_dl["status"])
        elif (paths.datasets_dir / ds_id).is_dir() and any((paths.datasets_dir / ds_id).iterdir()):
            status_str = "downloaded_unaudited"
        else:
            status_str = "not_downloaded"

        results.append(
            DatasetInfo(
                id=ds_id,
                name=item["name"],
                source=item["source"],
                role=item["role"],
                status=status_str,
                clip_count=kept,
                splits=DatasetSplitCounts(
                    train=_count(splits_raw.get("train")),
                    val=_count(splits_raw.get("val")),
                    locked_test=_count(splits_raw.get("locked_test")),
                    cross_test=_count(splits_raw.get("cross_test")),
                    fall_calib=_count(splits_raw.get("fall_calib")),
                ),
            )
        )

    return DatasetsListResponse(
        datasets=results,
        manifest_present=manifest_present,
        audit_status=audit,
        locked_test_sha256=manifest.get("locked_test_sha256") if isinstance(manifest.get("locked_test_sha256"), str) else None,
    )


@router.post("/datasets/pull", response_model=TrainingJobCreatedResponse)
async def pull_datasets(payload: DatasetPullRequest, request: Request) -> TrainingJobCreatedResponse:
    invalid = [d for d in payload.dataset_ids if d not in ALLOWED_DATASET_IDS]
    if invalid:
        raise HTTPException(status_code=400, detail=f"Unsupported dataset_ids: {invalid}")
    runner = _runner(request)
    try:
        state = runner.start_dataset_pull(
            dataset_ids=payload.dataset_ids,
            limit_per_class=payload.limit_per_class,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return TrainingJobCreatedResponse(
        job_id=state.job_id,
        job_type=state.job_type,
        status=state.status,
        created_at_utc=state.created_at_utc,
    )


@router.get("/jobs", response_model=list[TrainingJobStatusResponse])
async def list_training_jobs(request: Request) -> list[TrainingJobStatusResponse]:
    runner = _runner(request)
    return runner.list_jobs(limit=10)


@router.post("/jobs", response_model=TrainingJobCreatedResponse)
async def create_training_job(
    payload: TrainingJobCreateRequest,
    request: Request,
) -> TrainingJobCreatedResponse:
    runner = _runner(request)
    try:
        state = runner.start_training_job(
            job_type=payload.job_type,
            epochs=payload.epochs,
            batch_size=payload.batch_size,
            lr=payload.lr,
            device=payload.device,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return TrainingJobCreatedResponse(
        job_id=state.job_id,
        job_type=state.job_type,
        status=state.status,
        created_at_utc=state.created_at_utc,
    )


@router.get("/jobs/{job_id}", response_model=TrainingJobStatusResponse)
async def get_training_job(job_id: str, request: Request) -> TrainingJobStatusResponse:
    runner = _runner(request)
    status = runner.get_job(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Training job not found.")
    return status


@router.post("/jobs/{job_id}/stop", response_model=TrainingJobStatusResponse)
async def stop_training_job(job_id: str, request: Request) -> TrainingJobStatusResponse:
    runner = _runner(request)
    status = runner.stop_job(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Training job not found.")
    return status


@router.get("/models", response_model=ModelsListResponse)
async def list_models(request: Request) -> ModelsListResponse:
    paths = _paths(request)
    worker = request.app.state.worker
    active_id = worker.backend.active_model_id

    models = _collect_local_models(paths, active_id)
    bench_path = paths.runtime_dir / "benchmark_results.json"
    benchmark_data: dict[str, Any] | None = None
    benchmark_available = False
    if bench_path.is_file():
        try:
            loaded = json.loads(bench_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                benchmark_data = loaded
                benchmark_available = True
        except json.JSONDecodeError:
            benchmark_data = None

    return ModelsListResponse(
        active_model_id=active_id,
        benchmark_available=benchmark_available,
        models=models,
        benchmark=benchmark_data,
    )


@router.post("/models/activate", response_model=ModelActivateResponse)
async def activate_model(
    payload: ModelActivateRequest,
    request: Request,
) -> ModelActivateResponse:
    worker = request.app.state.worker
    allowed_ids = {"dual_stream_onnx", "pose_fallback", "motion_fallback"}
    if payload.model_id not in allowed_ids:
        raise HTTPException(status_code=404, detail="Requested model_id not found on disk.")

    reloaded, message = worker.activate_model(payload.model_id)
    if not reloaded:
        raise HTTPException(409, message)
    return ModelActivateResponse(
        active_model_id=worker.backend.active_model_id,
        reloaded=reloaded,
        message=message,
    )
