"""SessionStart brief printer for ChildWatch (Full Config A).

Reads docs/project_manifest.json and prints a concise UTF-8 Windows-safe
summary of project status, guardrails, artifacts on disk, and next prompt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing SSOT manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _count_files(directory: Path, suffix: str | None = None) -> int:
    if not directory.is_dir():
        return 0
    if suffix is None:
        return sum(1 for item in directory.iterdir() if item.is_file())
    return sum(1 for item in directory.iterdir() if item.is_file() and item.suffix.lower() == suffix.lower())


def main() -> int:
    root = _repo_root()
    manifest_path = root / "docs" / "project_manifest.json"
    try:
        manifest = _load_manifest(manifest_path)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"[ERROR] Cannot read {manifest_path}: {exc}", file=sys.stderr)
        return 1

    project = manifest.get("project", {})
    epics = manifest.get("epics", [])
    done_epics = [e["id"] for e in epics if e.get("status") == "done"]
    in_progress = [e["id"] for e in epics if e.get("status") == "in_progress"]
    next_epics = [e for e in epics if e.get("status") not in ("done", "skipped")]

    onnx_count = _count_files(root / "models" / "onnx", ".onnx")
    trt_count = _count_files(root / "models" / "trt", ".engine")
    demo_clips = _count_files(root / "runtime" / "demo_clips")
    frontend_built = (root / "frontend" / "out" / "index.html").is_file()
    dataset_manifest_exists = (root / "datasets" / "dataset_manifest.json").is_file()
    benchmark_exists = (root / "runtime" / "benchmark_results.json").is_file()

    print("=" * 72)
    print(f"ChildWatch Session Brief | {project.get('name', 'ChildWatch')} ({project.get('profile', 'Full Config A')})")
    print("=" * 72)
    print(f"Version        : {project.get('version', 'unknown')}")
    print(f"Target Edge    : {project.get('target_edge', 'Jetson Orin Nano 8GB Super 25W')}")
    print(f"Last SSOT Sync : {manifest.get('last_synced_utc', 'never')}")
    print(f"Epics Done     : {len(done_epics)}/{len(epics)} {done_epics}")
    if in_progress:
        print(f"In Progress    : {in_progress}")
    if next_epics:
        nxt = next_epics[0]
        print(f"Next Recommended: {nxt['id']} ({nxt.get('prompt', '')}) - {nxt.get('title', '')} [Owner: {nxt.get('owner', 'neon high')}]")
    else:
        print("Next Recommended: All planned epics completed.")

    print("-" * 72)
    print("Disk Snapshot:")
    print(f"  - docs/PROJECT_STATE.md        : {'OK' if (root / 'docs' / 'PROJECT_STATE.md').is_file() else 'MISSING'}")
    print(f"  - datasets/dataset_manifest    : {'PRESENT' if dataset_manifest_exists else 'NOT YET GENERATED'}")
    print(f"  - models/onnx (*.onnx)         : {onnx_count}/4")
    print(f"  - models/trt (*.engine)        : {trt_count}/4")
    print(f"  - runtime/demo_clips files     : {demo_clips}")
    print(f"  - runtime/benchmark_results    : {'PRESENT' if benchmark_exists else 'NOT YET MEASURED'}")
    print(f"  - frontend/out/index.html      : {'BUILT' if frontend_built else 'NOT BUILT'}")
    print("-" * 72)
    print("Mandatory Reminders:")
    print("  1. Read GEMINI.md, docs/PROJECT_STATE.md, docs/API_CONTRACT.md before coding.")
    print("  2. Edit ONLY docs/project_manifest.json, then run sync_project_state.py --stamp.")
    print("  3. Report honestly with command + exit code + label (DA DO THAT / MOI CODE / CHUA KIEM CHUNG TREN JETSON).")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
