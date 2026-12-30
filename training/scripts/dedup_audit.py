"""Streaming SHA-256 + pHash/dHash deduplication, 0%-leakage group split, and demo clip generator.

Scans datasets/ across the 6 clean CCTV presets:
  - Main violence pool: rwf2000, airtlab, surv_fight, rlvs_clean -> train / val / locked_test
  - Out-of-domain cross test: unidatapro_cross_test -> 100% cross_test (NEVER in train/val)
  - Fall calibration pool: gmdcsa24_fall -> 100% fall_calib (Channel F)

Verifies 100% OpenCV readability, groups by normalized `source_stem` to guarantee
0% leakage across train/val/locked_test, records deterministic locked_test SHA-256,
writes datasets/dataset_manifest.json, and exports 6-9 multi-scenario demo clips
to runtime/demo_clips/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import imagehash
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"
DEMO_CLIPS_DIR = REPO_ROOT / "runtime" / "demo_clips"

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mkv", ".mov", ".webm", ".mpg", ".mpeg")
MAIN_POOL_DATASETS: tuple[str, ...] = ("rwf2000", "airtlab", "surv_fight", "rlvs_clean")
ALL_PRESETS: tuple[str, ...] = (
    "rwf2000",
    "airtlab",
    "surv_fight",
    "rlvs_clean",
    "unidatapro_cross_test",
    "gmdcsa24_fall",
)

STEM_SUFFIX_RE = re.compile(
    r"(?:[_-]?(?:clip|part|seg|segment|cam|camera|view|aug|copy|v)\d+|[_-]\d+|\(\d+\))$",
    flags=re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _extract_base_stem(path: Path) -> str:
    """Strip clip/camera/numeric suffixes to recover the normalized source stem."""
    stem = path.stem.strip().lower()
    prev = ""
    cur = stem
    while cur != prev:
        prev = cur
        cur = STEM_SUFFIX_RE.sub("", cur).strip("_- ")
    # Also collapse camera index tokens like "cam1" / "cam2" inside stem
    cur = re.sub(r"cam[12]", "cam", cur)
    return cur or stem


def normalize_source_stem(dataset_id: str, label_int: int, path: Path) -> str:
    """Group clips from the same source video/camera together to prevent split leakage."""
    base = _extract_base_stem(path)
    if dataset_id == "rwf2000":
        # RWF-2000 extracts Fight and NonFight clips from the same YouTube video:
        # omit label_int so segments from one source video always share one split.
        return f"{dataset_id}:{base}"
    # Keep label_int for datasets like AIRTLab where numeric IDs repeat across labels
    # while still grouping cam1/cam2 of the same recorded scene together.
    return f"{dataset_id}:{label_int}:{base}"


def infer_label(dataset_id: str, path: Path) -> tuple[int, str] | None:
    """Return (binary_label, category_name) or None if ambiguous."""
    rel_lower = "/".join(part.lower() for part in path.relative_to(DATASETS_DIR).parts)
    parent_lower = path.parent.name.lower()
    name_lower = path.stem.lower()

    if dataset_id == "gmdcsa24_fall":
        # GMDCSA-24: Fall vs ADL (Activities of Daily Living)
        if any(tok in rel_lower for tok in ("adl", "non_fall", "nonfall", "normal", "not_fall")):
            return (0, "non_fall")
        if "fall" in rel_lower:
            return (1, "fall")
        return (1, "fall")

    if dataset_id == "unidatapro_cross_test":
        if any(tok in rel_lower for tok in ("nonfight", "non_fight", "non-fight", "nonviolent", "non_violent", "nofight", "normal", "safe")):
            return (0, "non_fight")
        return (1, "fight")

    # Main violence pool: check negative tokens FIRST because "nonfight" contains "fight"!
    neg_tokens = (
        "nonfight",
        "non_fight",
        "non-fight",
        "nofight",
        "no_fight",
        "no-fight",
        "nonviolent",
        "non_violent",
        "non-violent",
        "nonviolence",
        "non_violence",
        "non-violence",
        "normal",
        "playful",
    )
    pos_tokens = ("fight", "violent", "violence", "fi")

    # Inspect directory names first (most reliable)
    dir_tokens = [p.lower() for p in path.relative_to(DATASETS_DIR / dataset_id).parts[:-1]]
    for tok in dir_tokens:
        if any(neg in tok for neg in neg_tokens):
            return (0, "playful" if dataset_id == "airtlab" else "non_fight")
    for tok in dir_tokens:
        if any(pos == tok or (pos in tok and pos != "fi") for pos in pos_tokens):
            return (1, "fight")

    # Fallback to filename prefix (e.g., fi001.avi vs no001.avi in SurvFight/Hockey style)
    if any(neg in name_lower for neg in neg_tokens) or name_lower.startswith(("no", "nv_", "nf_")):
        return (0, "playful" if dataset_id == "airtlab" else "non_fight")
    if any(pos in name_lower for pos in ("fight", "viol")) or name_lower.startswith(("fi", "v_")):
        return (1, "fight")

    # Parent folder fallback
    if "non" in parent_lower or "no" == parent_lower[:2]:
        return (0, "playful" if dataset_id == "airtlab" else "non_fight")
    return None


def inspect_video_and_hashes(path: Path) -> dict[str, Any] | None:
    """Open video via OpenCV, verify readable frames, and extract 3-frame pHash + dHash."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # Read first valid frame to guarantee codec works
        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            return None
        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]
        if fps <= 0.0 or fps > 240.0:
            fps = 25.0

        # Sample up to 3 frames (20%, 50%, 80%)
        sample_frames = [first_frame]
        if total_frames >= 5:
            for ratio in (0.20, 0.50, 0.80):
                idx = max(0, min(total_frames - 1, int(total_frames * ratio)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok_f, fr = cap.read()
                if ok_f and fr is not None and fr.size > 0:
                    sample_frames.append(fr)
        else:
            # Sequential fallback for containers without accurate frame count
            count = 1
            while count < 60:
                ok_f, fr = cap.read()
                if not ok_f or fr is None:
                    break
                count += 1
                if count in (5, 15, 25):
                    sample_frames.append(fr)
            total_frames = max(total_frames, count)

        # Keep up to 3 representative frames (skip duplicate first if >=4)
        chosen = sample_frames[1:4] if len(sample_frames) >= 4 else sample_frames[:3]
        phashes: list[str] = []
        dhashes: list[str] = []
        for fr in chosen:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            phashes.append(str(imagehash.phash(pil_img)))
            dhashes.append(str(imagehash.dhash(pil_img)))

        duration_sec = round(float(total_frames) / float(max(1.0, fps)), 3)
        return {
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "frame_count": int(total_frames),
            "duration_sec": duration_sec,
            "phash": phashes[len(phashes) // 2],
            "dhash": dhashes[len(dhashes) // 2],
            "phashes": phashes,
            "dhashes": dhashes,
        }
    finally:
        cap.release()


def _is_near_duplicate(
    phash_hex: str,
    dhash_hex: str,
    seen_hashes: list[tuple[imagehash.ImageHash, imagehash.ImageHash]],
    max_hamming: int = 4,
) -> bool:
    p_obj = imagehash.hex_to_hash(phash_hex)
    d_obj = imagehash.hex_to_hash(dhash_hex)
    for prev_p, prev_d in seen_hashes:
        if (p_obj - prev_p) <= max_hamming and (d_obj - prev_d) <= max_hamming:
            return True
    seen_hashes.append((p_obj, d_obj))
    return False


def stratified_group_split(
    records: list[dict[str, Any]],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> None:
    """Assign 'train' / 'val' / 'locked_test' grouped strictly by source_stem with 0% leakage."""
    # Group records by (dataset_id, label, source_stem) so stems NEVER cross splits
    stem_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        stem_groups[rec["source_stem"]].append(rec)

    # Stratify groups by (dataset_id, majority_label)
    buckets: dict[tuple[str, int], list[str]] = defaultdict(list)
    for stem, grp in stem_groups.items():
        ds = grp[0]["dataset_id"]
        maj_label = 1 if sum(r["label"] for r in grp) >= (len(grp) / 2.0) else 0
        buckets[(ds, maj_label)].append(stem)

    rng = random.Random(seed)
    for bucket_key in sorted(buckets.keys()):
        stems = sorted(buckets[bucket_key])
        rng.shuffle(stems)
        total_clips = sum(len(stem_groups[s]) for s in stems)
        target_val = max(1, int(round(total_clips * val_ratio))) if len(stems) >= 3 else 0
        target_test = max(1, int(round(total_clips * (1.0 - train_ratio - val_ratio)))) if len(stems) >= 3 else 0

        val_count = 0
        test_count = 0
        for stem in stems:
            grp = stem_groups[stem]
            if test_count < target_test:
                split = "locked_test"
                test_count += len(grp)
            elif val_count < target_val:
                split = "val"
                val_count += len(grp)
            else:
                split = "train"
            for rec in grp:
                rec["split"] = split


def _rwf2000_labelfree_key(rec: dict[str, Any]) -> str:
    """Derive a label-free source key for an rwf2000 record to audit cross-label leakage."""
    rel_path = rec.get("relative_path")
    if rel_path:
        return f"rwf2000:{_extract_base_stem(Path(str(rel_path)))}"
    raw_stem = str(rec.get("source_stem", "")).strip().lower()
    stripped = re.sub(r"^rwf2000:[01]:", "rwf2000:", raw_stem)
    if stripped.startswith("rwf2000:"):
        base_part = stripped[len("rwf2000:") :]
        return f"rwf2000:{_extract_base_stem(Path(base_part))}"
    return f"rwf2000:{_extract_base_stem(Path(raw_stem))}"


def verify_zero_leakage(records: list[dict[str, Any]]) -> dict[str, int]:
    """Assert 0 overlap in source_stem, sha256, and label-free rwf2000 stems across splits."""
    by_split_stems: dict[str, set[str]] = defaultdict(set)
    by_split_sha: dict[str, set[str]] = defaultdict(set)
    rwf_labelfree: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        sp = rec["split"]
        if sp in ("train", "val", "locked_test"):
            by_split_stems[sp].add(rec["source_stem"])
            by_split_sha[sp].add(rec["sha256"])
            if rec.get("dataset_id") == "rwf2000":
                rwf_labelfree[sp].add(_rwf2000_labelfree_key(rec))

    overlaps = {
        "train_val_stem": len(by_split_stems["train"] & by_split_stems["val"]),
        "train_test_stem": len(by_split_stems["train"] & by_split_stems["locked_test"]),
        "val_test_stem": len(by_split_stems["val"] & by_split_stems["locked_test"]),
        "train_test_sha256": len(by_split_sha["train"] & by_split_sha["locked_test"]),
        "val_test_sha256": len(by_split_sha["val"] & by_split_sha["locked_test"]),
        "rwf2000_train_val_labelfree": len(rwf_labelfree["train"] & rwf_labelfree["val"]),
        "rwf2000_train_test_labelfree": len(rwf_labelfree["train"] & rwf_labelfree["locked_test"]),
        "rwf2000_val_test_labelfree": len(rwf_labelfree["val"] & rwf_labelfree["locked_test"]),
    }
    total_leak = sum(overlaps.values())
    if total_leak != 0:
        raise RuntimeError(f"LEAKAGE DETECTED: {overlaps}")
    overlaps["total_leakage"] = 0
    return overlaps


def _export_demo_clip_mp4(src: Path, dst: Path) -> bool:
    """Copy MP4 directly or transcode AVI/MKV to MP4 for clean OpenCV & browser playback."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".mp4":
        shutil.copy2(src, dst)
        return True
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        return False
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        if fps <= 0 or fps > 60:
            fps = 15.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(dst), fourcc, fps, (w, h))
        frames_written = 0
        try:
            while frames_written < int(fps * 8):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                writer.write(frame)
                frames_written += 1
        finally:
            writer.release()
        return frames_written > 0 and dst.is_file() and dst.stat().st_size > 1024
    finally:
        cap.release()


def export_demo_clips(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Export 6-9 multi-scenario sample clips from test/fall pools to runtime/demo_clips/."""
    DEMO_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    for old in DEMO_CLIPS_DIR.glob("demo_*.mp4"):
        old.unlink(missing_ok=True)

    fight_pool = [r for r in records if r["split"] == "locked_test" and r["label"] == 1]
    playful_pool = [
        r for r in records if r["split"] == "locked_test" and r["dataset_id"] == "airtlab" and r["label"] == 0
    ]
    if len(playful_pool) < 3:
        playful_pool.extend(
            r for r in records if r["split"] == "locked_test" and r["label"] == 0 and r not in playful_pool
        )
    fall_pool = [r for r in records if r["split"] == "fall_calib" and r["label"] == 1]

    selected_plan = [
        ("fight", fight_pool[:3]),
        ("playful", playful_pool[:3]),
        ("fall", fall_pool[:3]),
    ]

    exported: list[dict[str, str]] = []
    for category, items in selected_plan:
        for idx, rec in enumerate(items, start=1):
            src = REPO_ROOT / rec["relative_path"]
            dst = DEMO_CLIPS_DIR / f"demo_{category}_{idx:02d}.mp4"
            if _export_demo_clip_mp4(src, dst):
                exported.append(
                    {
                        "id": dst.stem,
                        "category": category,
                        "source_dataset": rec["dataset_id"],
                        "path": str(dst.relative_to(REPO_ROOT)).replace("\\", "/"),
                    }
                )
    return exported


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dedup audit, 0% leakage split, and demo clip export.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-hamming", type=int, default=4, help="Max pHash+dHash Hamming distance for near-duplicates.")
    args = parser.parse_args(argv)

    seen_sha256: set[str] = set()
    seen_perceptual: list[tuple[imagehash.ImageHash, imagehash.ImageHash]] = []

    kept_records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "scanned_files": 0,
        "corrupt_or_unreadable": 0,
        "ambiguous_label_skipped": 0,
        "exact_sha256_dups_removed": 0,
        "perceptual_dups_removed": 0,
        "per_dataset": {},
    }

    for preset_id in ALL_PRESETS:
        ds_dir = DATASETS_DIR / preset_id
        ds_stat = {
            "scanned": 0,
            "kept": 0,
            "corrupt": 0,
            "exact_dup": 0,
            "perceptual_dup": 0,
            "splits": {"train": 0, "val": 0, "locked_test": 0, "cross_test": 0, "fall_calib": 0},
        }
        if not ds_dir.is_dir():
            stats["per_dataset"][preset_id] = ds_stat
            continue

        video_files = sorted(
            p for p in ds_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        print(f"[AUDIT] Scanning {preset_id}: {len(video_files)} video files...")

        for vpath in video_files:
            stats["scanned_files"] += 1
            ds_stat["scanned"] += 1

            inferred = infer_label(preset_id, vpath)
            if inferred is None:
                stats["ambiguous_label_skipped"] += 1
                continue
            label_int, category_name = inferred

            sha = compute_sha256(vpath)
            if sha in seen_sha256:
                stats["exact_sha256_dups_removed"] += 1
                ds_stat["exact_dup"] += 1
                continue

            meta = inspect_video_and_hashes(vpath)
            if meta is None:
                stats["corrupt_or_unreadable"] += 1
                ds_stat["corrupt"] += 1
                continue

            if _is_near_duplicate(meta["phash"], meta["dhash"], seen_perceptual, max_hamming=args.max_hamming):
                stats["perceptual_dups_removed"] += 1
                ds_stat["perceptual_dup"] += 1
                continue

            seen_sha256.add(sha)
            rel_path = str(vpath.relative_to(REPO_ROOT)).replace("\\", "/")
            stem = normalize_source_stem(preset_id, label_int, vpath)
            fixed_split = (
                "cross_test"
                if preset_id == "unidatapro_cross_test"
                else ("fall_calib" if preset_id == "gmdcsa24_fall" else "pending")
            )
            kept_records.append(
                {
                    "clip_id": sha[:16],
                    "dataset_id": preset_id,
                    "relative_path": rel_path,
                    "source_stem": stem,
                    "sha256": sha,
                    "phash": meta["phash"],
                    "dhash": meta["dhash"],
                    "label": label_int,
                    "category": category_name,
                    "is_hard_negative_source": bool(preset_id == "airtlab" and label_int == 0),
                    "split": fixed_split,
                    "width": meta["width"],
                    "height": meta["height"],
                    "fps": meta["fps"],
                    "frame_count": meta["frame_count"],
                    "duration_sec": meta["duration_sec"],
                }
            )
            ds_stat["kept"] += 1

        stats["per_dataset"][preset_id] = ds_stat

    main_records = [r for r in kept_records if r["dataset_id"] in MAIN_POOL_DATASETS]
    if not main_records:
        print("[ERROR] No valid clips found in main violence pool datasets.", file=sys.stderr)
        return 1

    stratified_group_split(main_records, seed=args.seed)
    leakage_audit = verify_zero_leakage(kept_records)

    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "positive": 0, "negative": 0})
    for rec in kept_records:
        sp = rec["split"]
        split_counts[sp]["total"] += 1
        if rec["label"] == 1:
            split_counts[sp]["positive"] += 1
        else:
            split_counts[sp]["negative"] += 1
        stats["per_dataset"][rec["dataset_id"]]["splits"][sp] += 1

    # Deterministic SHA-256 fingerprint of locked_test
    locked_rows = sorted(
        (r["relative_path"], r["sha256"], r["label"])
        for r in kept_records
        if r["split"] == "locked_test"
    )
    locked_hasher = hashlib.sha256()
    for rel, sha, lbl in locked_rows:
        locked_hasher.update(f"{rel}|{sha}|{lbl}\n".encode("utf-8"))
    locked_test_sha256 = locked_hasher.hexdigest()

    demo_clips = export_demo_clips(kept_records)

    manifest = {
        "schema_version": "2.0",
        "generated_utc": utc_now(),
        "seed": args.seed,
        "locked_test_sha256": locked_test_sha256,
        "leakage_audit": leakage_audit,
        "split_counts": dict(split_counts),
        "audit_stats": stats,
        "demo_clips": demo_clips,
        "clips": kept_records,
    }

    manifest_path = DATASETS_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ DEDUP & SPLIT AUDIT SUMMARY ================")
    print(f"Total scanned     : {stats['scanned_files']}")
    print(f"Total kept (clean): {len(kept_records)}")
    print(f"Corrupt dropped   : {stats['corrupt_or_unreadable']}")
    print(f"Exact SHA256 dups : {stats['exact_sha256_dups_removed']}")
    print(f"pHash/dHash dups  : {stats['perceptual_dups_removed']}")
    print(f"Leakage count     : {leakage_audit['total_leakage']}")
    print(f"locked_test SHA256: {locked_test_sha256}")
    for sp, counts in sorted(split_counts.items()):
        print(f"  - {sp:12s}: total={counts['total']} (pos={counts['positive']}, neg={counts['negative']})")
    print(f"Demo clips created: {len(demo_clips)} -> {DEMO_CLIPS_DIR}")
    print(f"Manifest saved    : {manifest_path}")
    print("=============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
