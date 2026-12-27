"""Tests for EPIC-04b: Training Studio APIs (6 contract routes + job runner)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.job_runner import TrainingJobRunner
from backend.app.main import create_app


def test_training_datasets_catalog_and_pull_validation() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/api/v1/training/datasets")
        assert resp.status_code == 200
        data = resp.json()
        ids = [d["id"] for d in data["datasets"]]
        assert ids == [
            "rwf2000",
            "airtlab",
            "surv_fight",
            "rlvs_clean",
            "unidatapro_cross_test",
            "gmdcsa24_fall",
        ]

        bad = client.post(
            "/api/v1/training/datasets/pull",
            json={"dataset_ids": ["unknown_dataset"]},
        )
        assert bad.status_code == 400


def test_job_runner_executes_and_parses_epoch_metrics(tmp_path: Path) -> None:
    runner = TrainingJobRunner(repo_root=tmp_path)
    cmd = [
        sys.executable,
        "-c",
        (
            'print(\'EPOCH_METRIC {"epoch": 1, "train_loss": 0.42, "val_loss": 0.35, "val_f1": 0.84}\')\n'
            'print(\'CHECKPOINT_SAVED: models/checkpoints/demo_best.pt\')\n'
        ),
    ]
    state = runner._spawn_job("train_2a_dyadgcn", cmd, total_epochs=2)
    for _ in range(40):
        status = runner.get_job(state.job_id)
        assert status is not None
        if status.status in ("completed", "failed"):
            break
        time.sleep(0.1)

    final = runner.get_job(state.job_id)
    assert final is not None
    assert final.status == "completed"
    assert final.exit_code == 0
    assert final.progress == 1.0
    assert len(final.epoch_metrics) == 1
    assert final.epoch_metrics[0].val_f1 == 0.84
    assert final.checkpoint_path == "models/checkpoints/demo_best.pt"
    assert any("[START]" in line for line in final.tail_logs)
    assert any("[DONE]" in line for line in final.tail_logs)
    assert len(runner.list_jobs()) == 1

    # Verify stop_job cleanly stops a running process and records [STOP] log
    long_cmd = [sys.executable, "-c", "import time; print('READY', flush=True); time.sleep(30)"]
    long_job = runner._spawn_job("extract_pose", long_cmd, total_epochs=1)
    time.sleep(0.3)
    stopped = runner.stop_job(long_job.job_id)
    assert stopped is not None
    assert stopped.status == "stopped"
    assert any("[STOP]" in line for line in stopped.tail_logs)


def test_training_jobs_list_endpoint() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/api/v1/training/jobs")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)


def test_training_models_and_activate_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        models_resp = client.get("/api/v1/training/models")
        assert models_resp.status_code == 200
        body = models_resp.json()
        assert "models" in body
        assert "benchmark_available" in body

        # Invalid model_id rejected with 404
        bad_act = client.post(
            "/api/v1/training/models/activate",
            json={"model_id": "../evil.onnx"},
        )
        assert bad_act.status_code == 404

        # Valid built-in fallback mode activation succeeds
        ok_act = client.post(
            "/api/v1/training/models/activate",
            json={"model_id": "motion_fallback"},
        )
        assert ok_act.status_code == 200
        assert ok_act.json()["reloaded"] is True
        assert ok_act.json()["active_model_id"] == "motion_fallback"

        # Unknown job_id returns 404
        assert client.get("/api/v1/training/jobs/job-000000000000").status_code == 404
        assert client.get("/api/v1/training/jobs/../../bad").status_code == 404
