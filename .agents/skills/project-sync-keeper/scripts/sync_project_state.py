"""SSOT synchronizer & architecture guardrail auditor for ChildWatch (Full Config A).

Reads docs/project_manifest.json + live disk state, runs forbidden-term audit on
core contract/governance files, and generates docs/PROJECT_STATE.md.

Usage:
    python .agents/skills/project-sync-keeper/scripts/sync_project_state.py [--stamp] [--check]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

AUDIT_TARGET_FILES: tuple[str, ...] = (
    "GEMINI.md",
    "AGENTS.md",
    "README.md",
    "docs/API_CONTRACT.md",
    "configs/config.orin_nano_1cam.yaml",
)

FORBIDDEN_TERMS: tuple[str, ...] = (
    "cấu hình b",
    "r7000 multi-cam",
    "videomae-v2-base",
    "pyside6",
    "kênh w hung khí",
)

EXPECTED_ONNX_MODELS: tuple[str, ...] = (
    "pose_672x384.onnx",
    "dyadgcn_lite.onnx",
    "videomae_v2_small.onnx",
    "yunet_mit.onnx",
)

EXPECTED_TRT_ENGINES: tuple[str, ...] = (
    "pose_672x384_fp16.engine",
    "dyadgcn_lite_fp16.engine",
    "videomae_v2_small_fp16.engine",
    "yunet_mit_fp16.engine",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def audit_forbidden_terms(root: Path) -> list[dict[str, Any]]:
    """Scan core governance/config files for forbidden architectural terms."""
    violations: list[dict[str, Any]] = []
    for rel_path in AUDIT_TARGET_FILES:
        file_path = root / rel_path
        if not file_path.is_file():
            violations.append(
                {
                    "file": rel_path,
                    "line": 0,
                    "term": "<MISSING_REQUIRED_FILE>",
                    "snippet": f"Required audited file not found: {rel_path}",
                }
            )
            continue
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line_no, raw_line in enumerate(lines, start=1):
            lowered = raw_line.lower()
            for term in FORBIDDEN_TERMS:
                if term in lowered:
                    violations.append(
                        {
                            "file": rel_path,
                            "line": line_no,
                            "term": term,
                            "snippet": raw_line.strip()[:140],
                        }
                    )
    return violations


def scan_disk_state(root: Path) -> dict[str, Any]:
    """Collect verified, factual inventory of files and runtime artifacts on disk."""
    specs_dir = root / "docs" / "specs"
    spec_files = sorted(p.name for p in specs_dir.glob("*.md")) if specs_dir.is_dir() else []

    onnx_dir = root / "models" / "onnx"
    onnx_present = {
        name: (onnx_dir / name).is_file() for name in EXPECTED_ONNX_MODELS
    }

    trt_dir = root / "models" / "trt"
    trt_present = {
        name: (trt_dir / name).is_file() for name in EXPECTED_TRT_ENGINES
    }

    demo_dir = root / "runtime" / "demo_clips"
    demo_clips = (
        sorted(p.name for p in demo_dir.iterdir() if p.is_file())
        if demo_dir.is_dir()
        else []
    )

    dataset_manifest_path = root / "datasets" / "dataset_manifest.json"
    dataset_summary: dict[str, Any] | None = None
    if dataset_manifest_path.is_file():
        try:
            dataset_summary = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            dataset_summary = {"error": "invalid_json"}

    benchmark_path = root / "runtime" / "benchmark_results.json"
    benchmark_summary: dict[str, Any] | None = None
    if benchmark_path.is_file():
        try:
            benchmark_summary = json.loads(benchmark_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            benchmark_summary = {"error": "invalid_json"}

    backend_modules = {
        rel: (root / rel).is_file()
        for rel in (
            "backend/pyproject.toml",
            "backend/app/main.py",
            "backend/app/core/config.py",
            "backend/app/core/models.py",
            "backend/app/core/db.py",
            "backend/app/core/job_runner.py",
            "backend/app/ai/privacy_blur.py",
            "backend/app/ai/dyad_tracker.py",
            "backend/app/ai/co_walking_veto.py",
            "backend/app/ai/pipeline.py",
            "backend/app/api/stream.py",
            "backend/app/api/events.py",
            "backend/app/api/training.py",
        )
    }

    training_scripts = {
        rel: (root / rel).is_file()
        for rel in (
            "training/scripts/download_all.py",
            "training/scripts/dedup_audit.py",
            "training/scripts/extract_pose_cache.py",
            "training/scripts/train_2a_dyadgcn.py",
            "training/scripts/train_2b_videomae_small.py",
            "training/scripts/train_fusion.py",
            "training/scripts/export_jetson_onnx.py",
            "training/scripts/run_train_all.ps1",
        )
    }

    deploy_files = {
        rel: (root / rel).is_file()
        for rel in (
            "deploy/jetson/mediamtx.yml",
            "deploy/jetson/02_build_trt_engines.sh",
            "deploy/jetson/README.md",
            "deploy/jetson/package_for_jetson.py",
            "deploy/jetson/systemd/safecam.service",
        )
    }

    return {
        "spec_files": spec_files,
        "onnx_present": onnx_present,
        "trt_present": trt_present,
        "demo_clips_count": len(demo_clips),
        "frontend_out_ready": (root / "frontend" / "out" / "index.html").is_file(),
        "dataset_manifest_present": dataset_manifest_path.is_file(),
        "dataset_summary": dataset_summary,
        "benchmark_present": benchmark_path.is_file(),
        "benchmark_summary": benchmark_summary,
        "sqlite_queue_present": (root / "runtime" / "events_queue.db").is_file(),
        "backend_modules": backend_modules,
        "training_scripts": training_scripts,
        "deploy_files": deploy_files,
    }


def render_project_state_md(
    manifest: dict[str, Any],
    disk: dict[str, Any],
    violations: list[dict[str, Any]],
) -> str:
    """Render deterministic Markdown for docs/PROJECT_STATE.md."""
    project = manifest.get("project", {})
    guardrails = manifest.get("guardrails", {})
    epics = manifest.get("epics", [])
    datasets = manifest.get("datasets", [])

    lines: list[str] = [
        "# PROJECT_STATE.md — Trạng Thái Dự Án ChildWatch (Tự Động Sinh)",
        "",
        "> **CẢNH BÁO:** File này được sinh tự động bởi `.agents/skills/project-sync-keeper/scripts/sync_project_state.py` từ `docs/project_manifest.json` và trạng thái đĩa thực tế. **KHÔNG SỬA TAY FILE NÀY.**",
        "",
        "## 1. Thông Tin Chung & Ranh Giới Kiến Trúc",
        "",
        f"- **Dự án:** {project.get('name', 'ChildWatch')} — `{project.get('profile', 'Full Config A')}`",
        f"- **Phiên bản:** `{project.get('version', '2.0.0')}`",
        f"- **Thiết bị đích:** {project.get('target_edge', 'NVIDIA Jetson Orin Nano 8GB Super (25W)')}",
        f"- **Camera & FPS:** {guardrails.get('camera_profile', '1 Camera @ 12 FPS (1 FPS hibernate)')}",
        f"- **Dual-Stream bắt buộc:** `{guardrails.get('tier1_pose', 'YOLO26s-pose 672x384')}` → `{guardrails.get('tier2a', 'DyadGCN-Lite')}` + `{guardrails.get('tier2b', 'VideoMAE-v2-Small (ViT-Small)')}`",
        f"- **Bảo vệ quyền riêng tư:** `{guardrails.get('privacy_blur', 'YUNET_MIT_UNION_POSE_HEAD')}`, tự xóa sau `{guardrails.get('auto_purge_days', 30)}` ngày, `audio_enabled={guardrails.get('audio_enabled', False)}`, `weapon_W={guardrails.get('weapon_w_enabled', False)}`",
        f"- **Lần đồng bộ SSOT cuối:** `{manifest.get('last_synced_utc', 'chưa gắn mốc')}`",
        f"- **Kiểm toán từ cấm (5 file lõi):** `{'PASS (0 vi phạm)' if not violations else f'FAIL ({len(violations)} vi phạm)'}`",
        "",
        "## 2. Tiến Độ Các EPIC (Nguồn: `docs/project_manifest.json`)",
        "",
        "| EPIC | Prompt | Mục tiêu | Phụ trách | Trạng thái | Nhãn kiểm chứng | Ghi chú thực đo |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for epic in epics:
        lines.append(
            f"| `{epic.get('id', '')}` | `{epic.get('prompt', '')}` | {epic.get('title', '')} | "
            f"`{epic.get('owner', '')}` | `{epic.get('status', 'pending')}` | "
            f"`{epic.get('verification_label', 'MỚI CODE - CHƯA TEST')}` | {epic.get('evidence', '-')} |"
        )

    lines.extend(
        [
            "",
            "## 3. Kiểm Kê Thực Tế Trên Đĩa (Disk Inventory)",
            "",
            f"- **Tài liệu Specs Config A giữ lại (`docs/specs/`):** {len(disk['spec_files'])} file (`{', '.join(disk['spec_files']) if disk['spec_files'] else 'không có'}`)",
            f"- **Dataset Manifest (`datasets/dataset_manifest.json`):** `{'CÓ' if disk['dataset_manifest_present'] else 'CHƯA CÓ'}`",
            f"- **Clip mẫu demo (`runtime/demo_clips/`):** `{disk['demo_clips_count']}` file",
            f"- **Benchmark thật (`runtime/benchmark_results.json`):** `{'CÓ' if disk['benchmark_present'] else 'CHƯA CÓ'}`",
            f"- **SQLite Queue (`runtime/events_queue.db`):** `{'CÓ' if disk['sqlite_queue_present'] else 'CHƯA TẠO'}`",
            f"- **Frontend Static Export (`frontend/out/index.html`):** `{'ĐÃ BUILD' if disk['frontend_out_ready'] else 'CHƯA BUILD'}`",
            "",
            "### 3.1. Mô Hình ONNX & TensorRT FP16",
            "",
            "| Model ONNX (`models/onnx/`) | Hiện diện | TensorRT Engine (`models/trt/`) | Hiện diện |",
            "| :--- | :---: | :--- | :---: |",
        ]
    )

    for onnx_name, trt_name in zip(EXPECTED_ONNX_MODELS, EXPECTED_TRT_ENGINES):
        onnx_ok = "CO" if disk["onnx_present"].get(onnx_name) else "CHUA"
        trt_ok = "CO" if disk["trt_present"].get(trt_name) else "CHUA"
        lines.append(f"| `{onnx_name}` | `{onnx_ok}` | `{trt_name}` | `{trt_ok}` |")

    lines.extend(
        [
            "",
            "### 3.2. Trạng Thái Mô-đun Backend, Training & Jetson Deploy",
            "",
            "| Nhóm | Đường dẫn | Hiện diện |",
            "| :--- | :--- | :---: |",
        ]
    )

    for group_name, mapping in (
        ("Backend", disk["backend_modules"]),
        ("Training", disk["training_scripts"]),
        ("Deploy", disk["deploy_files"]),
    ):
        for rel, exists in mapping.items():
            lines.append(f"| {group_name} | `{rel}` | `{'CO' if exists else 'CHUA'}` |")

    lines.extend(
        [
            "",
            "## 4. Danh Mục 6 Bộ Dataset CCTV Sạch Chuẩn Hóa",
            "",
            "| Mã Preset | Nguồn | Vai trò | Trạng thái |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for ds in datasets:
        lines.append(
            f"| `{ds.get('id', '')}` | `{ds.get('source', '')}` | {ds.get('role', '')} | `{ds.get('status', 'not_downloaded')}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Ghi Chú Đồng Bộ",
            "",
            "- Mọi số liệu đánh giá mô hình chỉ được hiển thị sau khi sinh thật từ `runtime/benchmark_results.json` (Zero-Fabrication).",
            "- Các chỉ số bo mạch Jetson Orin Nano 8GB Super (25W, `tegrastats`, TensorRT FP16, Fast-Path p95) luôn giữ nhãn `CHƯA KIỂM CHỨNG TRÊN JETSON` cho tới khi chạy thật trên bo mạch.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync docs/PROJECT_STATE.md from SSOT manifest and audit forbidden terms.")
    parser.add_argument("--stamp", action="store_true", help="Update last_synced_utc in docs/project_manifest.json before generating PROJECT_STATE.md.")
    parser.add_argument("--check", action="store_true", help="Verify docs/PROJECT_STATE.md matches generated output without writing.")
    args = parser.parse_args(argv)

    root = repo_root()
    manifest_path = root / "docs" / "project_manifest.json"
    state_path = root / "docs" / "PROJECT_STATE.md"

    if not manifest_path.is_file():
        print(f"[ERROR] Missing SSOT manifest: {manifest_path}", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"[ERROR] Invalid JSON in {manifest_path}: {exc}", file=sys.stderr)
        return 1

    violations = audit_forbidden_terms(root)
    if violations:
        print("[AUDIT FAIL] Forbidden architectural terms or missing required files detected:", file=sys.stderr)
        for v in violations:
            print(f"  - {v['file']}:{v['line']} | term={v['term']!r} | {v['snippet']}", file=sys.stderr)
        return 2

    if args.stamp and not args.check:
        manifest["last_synced_utc"] = utc_now_iso()
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    disk = scan_disk_state(root)
    rendered = render_project_state_md(manifest, disk, violations)

    if args.check:
        if not state_path.is_file():
            print(f"[CHECK FAIL] {state_path} does not exist.", file=sys.stderr)
            return 3
        current = state_path.read_text(encoding="utf-8")
        if current != rendered:
            print(f"[CHECK FAIL] {state_path} is out of sync with docs/project_manifest.json.", file=sys.stderr)
            return 3
        print("[OK] Audit passed (0 violations) and docs/PROJECT_STATE.md is up to date.")
        return 0

    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(rendered, encoding="utf-8")
    print(f"[OK] Audit passed (0 violations on {len(AUDIT_TARGET_FILES)} core files).")
    print(f"[OK] Generated {state_path} (last_synced_utc={manifest.get('last_synced_utc')}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
