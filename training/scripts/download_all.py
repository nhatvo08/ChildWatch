"""Download pretrained Config A weights and 6 clean CCTV datasets for ChildWatch.

Protects Windows C: drive by forcing HF_HOME, TORCH_HOME, and TEMP into
<repo>/.cache/. Removes temporary archive files after extraction.
Cleanly skips RLVS if Kaggle credentials are absent (never crashes).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
(CACHE_DIR / "huggingface").mkdir(parents=True, exist_ok=True)
(CACHE_DIR / "torch").mkdir(parents=True, exist_ok=True)
(CACHE_DIR / "tmp").mkdir(parents=True, exist_ok=True)
(CACHE_DIR / "kaggle").mkdir(parents=True, exist_ok=True)

# Protect C: drive on Windows before importing ML/hub libraries
os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "huggingface" / "hub")
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")
os.environ["KAGGLEHUB_CACHE"] = str(CACHE_DIR / "kaggle")
os.environ["TMP"] = str(CACHE_DIR / "tmp")
os.environ["TEMP"] = str(CACHE_DIR / "tmp")

MODELS_DIR = REPO_ROOT / "models"
ONNX_DIR = MODELS_DIR / "onnx"
CKPT_DIR = MODELS_DIR / "checkpoints"
DATASETS_DIR = REPO_ROOT / "datasets"

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mkv", ".mov", ".webm", ".mpg", ".mpeg")

DATASET_PRESETS: tuple[str, ...] = (
    "rwf2000",
    "airtlab",
    "surv_fight",
    "rlvs_clean",
    "unidatapro_cross_test",
    "gmdcsa24_fall",
)

YUNET_URLS: tuple[str, ...] = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def count_videos(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    total = 0
    for p in directory.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
            total += 1
    return total


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
        zf.extractall(dest_dir)


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_dir / member.name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe tar member path: {member.name}")
        tf.extractall(dest_dir)


def extract_and_cleanup_archives(root_dir: Path) -> int:
    """Recursively extract zip/tar archives inside root_dir and delete temp archive files."""
    extracted = 0
    for _pass in range(3):
        archives = [
            p
            for p in root_dir.rglob("*")
            if p.is_file()
            and (
                p.suffix.lower() == ".zip"
                or p.name.lower().endswith((".tar.gz", ".tgz", ".tar"))
            )
        ]
        if not archives:
            break
        for arc in archives:
            out_dir = arc.parent / arc.stem.replace(".tar", "")
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                if arc.suffix.lower() == ".zip":
                    _safe_extract_zip(arc, out_dir)
                else:
                    _safe_extract_tar(arc, out_dir)
                extracted += 1
                arc.unlink(missing_ok=True)
                print(f"[EXTRACT] Extracted and removed archive: {arc.name}")
            except Exception as exc:
                print(f"[WARN] Could not extract {arc}: {exc}", file=sys.stderr)
    return extracted


def _download_url(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "ChildWatch-Downloader/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)


def download_weights() -> dict[str, Any]:
    """Download YOLO26s-pose, YuNet MIT ONNX, and VideoMAE-v2-Small (ViT-Small) checkpoint."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    # 1. YOLO26s-pose (Ultralytics)
    yolo_dst = MODELS_DIR / "yolo26s-pose.pt"
    if yolo_dst.is_file() and yolo_dst.stat().st_size > 1_000_000:
        print(f"[OK] Pretrained weight exists: {yolo_dst}")
        results["yolo26s_pose"] = {"status": "ok", "path": str(yolo_dst), "bytes": yolo_dst.stat().st_size}
    else:
        print("[DOWNLOAD] Fetching yolo26s-pose.pt via Ultralytics...")
        try:
            from ultralytics import YOLO

            old_cwd = Path.cwd()
            os.chdir(str(MODELS_DIR))
            try:
                _ = YOLO("yolo26s-pose.pt")
            finally:
                os.chdir(str(old_cwd))
            if not yolo_dst.is_file():
                # Fallback search in current dir or ultralytics cache
                alt = REPO_ROOT / "yolo26s-pose.pt"
                if alt.is_file():
                    shutil.move(str(alt), str(yolo_dst))
            results["yolo26s_pose"] = {
                "status": "ok" if yolo_dst.is_file() else "failed",
                "path": str(yolo_dst),
                "bytes": yolo_dst.stat().st_size if yolo_dst.is_file() else 0,
            }
        except Exception as exc:
            print(f"[ERROR] Failed to download yolo26s-pose.pt: {exc}", file=sys.stderr)
            results["yolo26s_pose"] = {"status": "failed", "error": str(exc)}

    # 2. YuNet MIT ONNX (OpenCV Zoo)
    yunet_dst = ONNX_DIR / "yunet_mit.onnx"
    if yunet_dst.is_file() and yunet_dst.stat().st_size > 100_000:
        print(f"[OK] Pretrained weight exists: {yunet_dst}")
        results["yunet_mit"] = {"status": "ok", "path": str(yunet_dst), "bytes": yunet_dst.stat().st_size}
    else:
        downloaded = False
        last_err = ""
        for url in YUNET_URLS:
            try:
                print(f"[DOWNLOAD] Fetching yunet_mit.onnx from {url} ...")
                _download_url(url, yunet_dst)
                downloaded = True
                break
            except Exception as exc:
                last_err = str(exc)
                print(f"[WARN] YuNet mirror failed ({url}): {exc}", file=sys.stderr)
        if downloaded:
            import cv2

            det = cv2.FaceDetectorYN.create(str(yunet_dst), "", (320, 320), 0.15, 0.3, 500)
            ok = det is not None
            results["yunet_mit"] = {
                "status": "ok" if ok else "failed",
                "path": str(yunet_dst),
                "bytes": yunet_dst.stat().st_size,
            }
        else:
            results["yunet_mit"] = {"status": "failed", "error": last_err}

    # 3. VideoMAE-v2-Small (ViT-Small, distilled from Giant on K710 — NEVER ViT-Base!)
    vmae_dst = CKPT_DIR / "vit_s_k710_dl_from_giant.pth"
    if vmae_dst.is_file() and vmae_dst.stat().st_size > 50_000_000:
        print(f"[OK] Pretrained weight exists: {vmae_dst}")
        results["videomae_v2_small"] = {"status": "ok", "path": str(vmae_dst), "bytes": vmae_dst.stat().st_size}
    else:
        print("[DOWNLOAD] Fetching OpenGVLab/VideoMAE2 distill/vit_s_k710_dl_from_giant.pth (ViT-Small)...")
        try:
            from huggingface_hub import hf_hub_download

            cached_path = hf_hub_download(
                repo_id="OpenGVLab/VideoMAE2",
                filename="distill/vit_s_k710_dl_from_giant.pth",
                cache_dir=str(CACHE_DIR / "huggingface" / "hub"),
            )
            shutil.copy2(cached_path, vmae_dst)
            results["videomae_v2_small"] = {
                "status": "ok",
                "path": str(vmae_dst),
                "bytes": vmae_dst.stat().st_size,
            }
        except Exception as exc:
            print(f"[ERROR] Failed to download VideoMAE-v2-Small checkpoint: {exc}", file=sys.stderr)
            results["videomae_v2_small"] = {"status": "failed", "error": str(exc)}

    return results


def _clone_or_zip_github(repo_url: str, target_dir: Path) -> tuple[bool, str]:
    """Clone a public GitHub repo (shallow) or fallback to downloading main/master zip."""
    marker = target_dir / ".download_complete"
    if marker.is_file() and count_videos(target_dir) > 0:
        return True, f"already_present ({count_videos(target_dir)} videos)"

    if target_dir.exists() and not marker.is_file():
        shutil.rmtree(target_dir, ignore_errors=True)

    if not target_dir.exists():
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(target_dir)],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            extract_and_cleanup_archives(target_dir)
            marker.write_text(utc_now() + "\n", encoding="utf-8")
            return True, f"cloned ({count_videos(target_dir)} videos)"
        print(f"[WARN] git clone failed for {repo_url}: {proc.stderr.strip()}", file=sys.stderr)

    # Zip archive fallback
    clean_url = repo_url.rstrip("/")
    if clean_url.endswith(".git"):
        clean_url = clean_url[:-4]
    target_dir.mkdir(parents=True, exist_ok=True)
    for branch in ("main", "master"):
        zip_url = f"{clean_url}/archive/refs/heads/{branch}.zip"
        tmp_zip = CACHE_DIR / "tmp" / f"{target_dir.name}_{branch}.zip"
        try:
            _download_url(zip_url, tmp_zip, timeout=300)
            _safe_extract_zip(tmp_zip, target_dir)
            tmp_zip.unlink(missing_ok=True)
            extract_and_cleanup_archives(target_dir)
            marker.write_text(utc_now() + "\n", encoding="utf-8")
            return True, f"github_zip_{branch} ({count_videos(target_dir)} videos)"
        except Exception as exc:
            tmp_zip.unlink(missing_ok=True)
            print(f"[WARN] GitHub zip fallback ({branch}) failed: {exc}", file=sys.stderr)
    return False, "github_download_failed"


def _download_hf_dataset(repo_ids: tuple[str, ...], target_dir: Path) -> tuple[bool, str]:
    marker = target_dir / ".download_complete"
    if marker.is_file() and count_videos(target_dir) > 0:
        return True, f"already_present ({count_videos(target_dir)} videos)"

    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for repo_id in repo_ids:
        try:
            print(f"[DOWNLOAD] HuggingFace dataset snapshot: {repo_id} -> {target_dir}")
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(target_dir),
                cache_dir=str(CACHE_DIR / "huggingface" / "hub"),
                max_workers=8,
            )
            extract_and_cleanup_archives(target_dir)
            vids = count_videos(target_dir)
            if vids > 0:
                marker.write_text(utc_now() + "\n", encoding="utf-8")
                return True, f"hf:{repo_id} ({vids} videos)"
            last_err = f"{repo_id} downloaded but contained 0 video files"
        except Exception as exc:
            last_err = str(exc)
            print(f"[WARN] HF dataset {repo_id} failed: {exc}", file=sys.stderr)
    return False, last_err


def _has_kaggle_credentials() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        return True
    return bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))


def download_dataset(preset_id: str, limit_per_class: int | None = None) -> dict[str, Any]:
    """Download one of the 6 clean CCTV presets."""
    target_dir = DATASETS_DIR / preset_id
    print(f"\n--- Dataset [{preset_id}] ---")

    if preset_id == "rwf2000":
        ok, detail = _download_hf_dataset(
            ("A1mal/RWF-2000-Dataset", "DanJoshua/RWF-2000"),
            target_dir,
        )
        return {"id": preset_id, "status": "downloaded" if ok else "failed", "detail": detail, "video_count": count_videos(target_dir)}

    if preset_id == "airtlab":
        ok, detail = _clone_or_zip_github(
            "https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos.git",
            target_dir,
        )
        return {"id": preset_id, "status": "downloaded" if ok else "failed", "detail": detail, "video_count": count_videos(target_dir)}

    if preset_id == "surv_fight":
        ok, detail = _clone_or_zip_github(
            "https://github.com/sayibet/fight-detection-surv-dataset.git",
            target_dir,
        )
        return {"id": preset_id, "status": "downloaded" if ok else "failed", "detail": detail, "video_count": count_videos(target_dir)}

    if preset_id == "rlvs_clean":
        if count_videos(target_dir) > 0:
            return {"id": preset_id, "status": "downloaded", "detail": "already_present", "video_count": count_videos(target_dir)}
        if not _has_kaggle_credentials():
            msg = "Missing ~/.kaggle/kaggle.json (and KAGGLE_USERNAME/KAGGLE_KEY); skipped cleanly."
            print(f"[SKIP] rlvs_clean: {msg}")
            return {"id": preset_id, "status": "skipped_no_kaggle_token", "detail": msg, "video_count": 0}
        try:
            import kagglehub

            downloaded_path = Path(
                kagglehub.dataset_download("mohamedmustafa/real-life-violence-situations-dataset")
            )
            target_dir.mkdir(parents=True, exist_ok=True)
            # Copy videos cleanly (respecting optional limit_per_class)
            per_cls_counts: dict[str, int] = {}
            for src in sorted(downloaded_path.rglob("*")):
                if src.is_file() and src.suffix.lower() in VIDEO_EXTENSIONS:
                    cls_name = src.parent.name
                    if limit_per_class is not None and per_cls_counts.get(cls_name, 0) >= limit_per_class:
                        continue
                    dst_sub = target_dir / cls_name
                    dst_sub.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst_sub / src.name)
                    per_cls_counts[cls_name] = per_cls_counts.get(cls_name, 0) + 1
            return {
                "id": preset_id,
                "status": "downloaded",
                "detail": f"kaggle ({count_videos(target_dir)} videos)",
                "video_count": count_videos(target_dir),
            }
        except Exception as exc:
            print(f"[WARN] rlvs_clean Kaggle download failed cleanly: {exc}", file=sys.stderr)
            return {"id": preset_id, "status": "skipped_kaggle_error", "detail": str(exc), "video_count": 0}

    if preset_id == "unidatapro_cross_test":
        ok, detail = _download_hf_dataset(("UniDataPro/fight-detection-video",), target_dir)
        return {"id": preset_id, "status": "downloaded" if ok else "failed", "detail": detail, "video_count": count_videos(target_dir)}

    if preset_id == "gmdcsa24_fall":
        ok, detail = _clone_or_zip_github(
            "https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos.git",
            target_dir,
        )
        return {"id": preset_id, "status": "downloaded" if ok else "failed", "detail": detail, "video_count": count_videos(target_dir)}

    raise ValueError(f"Unsupported dataset preset: {preset_id}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download ChildWatch Config A weights and 6 clean CCTV datasets.")
    parser.add_argument(
        "--datasets",
        type=str,
        default=",".join(DATASET_PRESETS),
        help="Comma-separated dataset presets to pull.",
    )
    parser.add_argument("--limit-per-class", type=int, default=None, help="Optional cap per class for RLVS.")
    parser.add_argument("--skip-weights", action="store_true", help="Skip pretrained weight downloads.")
    parser.add_argument("--weights-only", action="store_true", help="Download only pretrained weights.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    status_report: dict[str, Any] = {
        "updated_utc": utc_now(),
        "cache_dir": str(CACHE_DIR),
        "weights": {},
        "datasets": {},
    }

    if not args.skip_weights:
        status_report["weights"] = download_weights()

    if not args.weights_only:
        requested = [item.strip() for item in args.datasets.split(",") if item.strip()]
        invalid = [item for item in requested if item not in DATASET_PRESETS]
        if invalid:
            print(f"[ERROR] Invalid dataset presets: {invalid}", file=sys.stderr)
            return 2
        for preset in requested:
            status_report["datasets"][preset] = download_dataset(preset, limit_per_class=args.limit_per_class)

    status_path = DATASETS_DIR / "download_status.json"
    status_path.write_text(json.dumps(status_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved download status to {status_path}")

    # Fail only if all requested weights failed or zero violence datasets were obtained.
    weights_failed = any(
        info.get("status") == "failed" for info in status_report["weights"].values()
    )
    if weights_failed:
        print("[ERROR] One or more required pretrained weights failed to download.", file=sys.stderr)
        return 1
    if not args.weights_only:
        total_vids = sum(int(d.get("video_count", 0)) for d in status_report["datasets"].values())
        if total_vids == 0:
            print("[ERROR] Zero videos downloaded across requested datasets.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
