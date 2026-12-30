"""Package clean Jetson Orin Nano 8GB Super runtime bundle (no training/datasets/node_modules).

Includes ONLY runtime directories:
  - backend/ (excluding __pycache__, .pytest_cache, tests)
  - configs/
  - deploy/jetson/
  - frontend/out/
  - models/onnx/

Outputs:
  - runtime/jetson_bundle/childwatch_jetson_runtime.tar.gz
  - runtime/jetson_bundle/SHA256SUMS
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from backend.app.ai.trt_pack import FILES, verify_sources

REQUIRED = {
    "backend/app/ai/trt_pack.py", "backend/app/ai/trt_runtime.py", "backend/app/ai/yunet.py",
    "deploy/jetson/check_fp16_clip.py", "deploy/jetson/systemd/safecam.service",
    "deploy/jetson/gate.py", "deploy/jetson/02_build_trt_engines.sh",
    "deploy/jetson/install_jetson.sh", "deploy/jetson/verify_jetson_live.sh",
    "deploy/jetson/mediamtx.yml", "models/onnx/SHA256SUMS",
} | {"models/onnx/" + n for n in FILES} | {
    "frontend/out/" + route + "index.html" for route in ("", "events/", "reports/", "accounts/", "training/")
}
OUT_DIR = REPO_ROOT / "runtime" / "jetson_bundle"

INCLUDE_ROOTS: tuple[str, ...] = (
    "backend",
    "configs",
    "deploy/jetson",
    "frontend/out",
    "models/onnx",
)

FORBIDDEN_PARTS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        "node_modules",
        ".venv",
        "venv",
        "datasets",
        "checkpoints",
        ".git",
        "_legacy_archive",
        "tests",
    }
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def should_include(rel_path: Path) -> bool:
    if "training" in rel_path.parts and rel_path.parts[:2] != ("frontend", "out"):
        return False
    if any(part.startswith(".env") or part == "runtime" for part in rel_path.parts):
        return False
    if rel_path.suffix.lower() in (
        ".pem",
        ".env",
        ".db",
        ".sqlite",
        ".log",
        ".key",
        ".pfx",
        ".mp4",
        ".jsonl",
    ):
        return False
    for part in rel_path.parts:
        if part in FORBIDDEN_PARTS:
            return False
    if rel_path.suffix.lower() in (".pyc", ".pyo", ".pt", ".pth", ".ckpt", ".engine", ".plan"):
        return False
    return True


def build_bundle(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "childwatch_jetson_runtime.tar.gz"
    sums_path = output_dir / "SHA256SUMS"

    included_files: list[str] = []
    models = REPO_ROOT / "models/onnx"
    verify_sources(models)
    for route in ("", "events", "reports", "accounts", "training"):
        if not (REPO_ROOT / "frontend/out" / route / "index.html").is_file():
            raise ValueError("Missing frontend route: " + route)
    with tarfile.open(archive_path, "w:gz") as tf:
        for rel_root in INCLUDE_ROOTS:
            base = REPO_ROOT / rel_root
            if not base.exists():
                continue
            for item in sorted(base.rglob("*")):
                if (
                    item.is_symlink()
                    or not item.is_file()
                    or not item.resolve().is_relative_to(base.resolve())
                ):
                    continue
                rel = item.relative_to(REPO_ROOT)
                if not should_include(rel):
                    continue
                arcname = f"childwatch-runtime/{rel.as_posix()}"
                if item.suffix in (".sh", ".service", ".conf"):
                    raw = item.read_bytes().replace(b"\r\n", b"\n")
                    info = tf.gettarinfo(str(item), arcname)
                    info.size = len(raw)
                    info.mode = 0o755 if item.suffix == ".sh" else 0o644
                    tf.addfile(info, io.BytesIO(raw))
                else:
                    tf.add(item, arcname=arcname)
                included_files.append(rel.as_posix())

    if not REQUIRED.issubset(included_files):
        raise ValueError(f"Missing runtime files: {sorted(REQUIRED.difference(included_files))}")
    archive_sha = sha256_file(archive_path)
    release = dict(
        target="orin-nano-8gb-1cam",
        version=None,
        archive_sha256=archive_sha,
        inventory=["childwatch-runtime/" + path for path in included_files],
        max_unresolved_cvss=None,
        licenses_approved=False,
    )
    (output_dir / "release.draft.json").write_text(json.dumps(release, indent=2), encoding="utf-8")
    sums_path.write_text(f"{archive_sha}  {archive_path.name}\n", encoding="utf-8")

    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "archive": archive_path.name,
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_sha,
        "file_count": len(included_files),
        "included_roots": list(INCLUDE_ROOTS),
        "has_frontend_out": any(f.startswith("frontend/out/") for f in included_files),
        "onnx_files": [f for f in included_files if f.startswith("models/onnx/") and f.endswith(".onnx")],
    }
    (output_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[OK] Packaged Jetson runtime bundle: {archive_path} "
        f"({manifest['archive_bytes']:,} bytes, {manifest['file_count']} files, "
        f"onnx={len(manifest['onnx_files'])}, frontend_out={manifest['has_frontend_out']})"
    )
    return manifest


def verify_bundle(output_dir: Path) -> int:
    sums_path = output_dir / "SHA256SUMS"
    manifest_path = output_dir / "bundle_manifest.json"
    if not sums_path.is_file() or not manifest_path.is_file():
        print("[FAIL] Missing SHA256SUMS or bundle_manifest.json", file=sys.stderr)
        return 1
    parts = sums_path.read_text(encoding="utf-8").strip().split()
    if len(parts) != 2 or parts[1] != "childwatch_jetson_runtime.tar.gz":
        print("[FAIL] Unexpected bundle checksum entry", file=sys.stderr)
        return 1
    expected_sha, fname = parts
    archive_path = output_dir / fname
    actual_sha = sha256_file(archive_path)
    if actual_sha != expected_sha:
        print(f"[FAIL] SHA256 mismatch: {actual_sha} != {expected_sha}", file=sys.stderr)
        return 1
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        names = {entry.name.removeprefix("childwatch-runtime/") for entry in members}
        if (not REQUIRED.issubset(names) or len(names) != len(members)
                or any(not entry.isfile() or not entry.name.startswith("childwatch-runtime/")
                       or ".." in Path(entry.name).parts or not should_include(Path(entry.name).relative_to("childwatch-runtime"))
                       for entry in members)):
            print("[FAIL] Unexpected or missing runtime files", file=sys.stderr)
            return 1
    if (not m.get("has_frontend_out") or len(m.get("onnx_files", [])) != 4
            or m.get("archive_sha256") != actual_sha or m.get("file_count") != len(names)
            or m.get("archive_bytes") != archive_path.stat().st_size):
        print(f"[FAIL] Incomplete runtime bundle: {m}", file=sys.stderr)
        return 1
    print(
        f"[VERIFY-BUNDLE PASS] {fname} | bytes={m['archive_bytes']:,} | files={m['file_count']} | "
        f"onnx=4 | frontend_out=True | sha256={actual_sha[:16]}..."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package lightweight Jetson Orin Nano runtime bundle.")
    parser.add_argument("--output-dir", type=str, default=str(OUT_DIR))
    parser.add_argument(
        "--verify", action="store_true", help="Verify existing bundle SHA256SUMS and contents."
    )
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    if args.verify:
        return verify_bundle(out)
    manifest = build_bundle(out)
    if manifest["file_count"] == 0:
        print("[ERROR] Bundle is empty!", file=sys.stderr)
        return 1
    return verify_bundle(out)


if __name__ == "__main__":
    raise SystemExit(main())
