"""Deterministic-seed Tier 2B training and Ablation Study (A1-A4) on PC (GTX 1650 4GB).

Zero external weight downloads: VideoMAE-v2-Small and 4-Segment ViT-Small are
initialized deterministically from --seed (default 731) for reproducible statistics.
Fusion weights alpha and best epochs are selected strictly on val, never on test.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn

from src.ingest.leakage import check_split_leakage
from src.ingest.manifest import load, sha
from src.ingest.roi import PairROIBuffer
from src.ingest.rwf import ROOT
from src.ops.lab import DATA
from src.perception.dyad import Pairs, tensor
from src.perception.pose import Pose, read_video
from src.perception.tracking import Tracker
from src.temporal.fusion import fuse_scores, joint_visibility
from src.temporal.tier2b import (
    VIDEOMAE_CKPT,
    VIT_SEG4_CKPT,
    build_tier2b,
)
from src.temporal.train import V2, V3, load_model, metrics, selection, write_report

ROI_CORPUS = ROOT / "roi-corpus-v2.npz"
ABLATION_REPORT = ROOT / "ablation_2b.json"


def extract_video_rois(path: Path, pose):
    """Extract up to 3 aligned (skeleton, natural ROI, masked ROI, 4-seg ROI) windows."""
    tracker, pairs = Tracker(10), Pairs()
    roi_nat = PairROIBuffer(max_pairs=8, max_slots=24, mask_background=False)
    roi_msk = PairROIBuffer(max_pairs=8, max_slots=24, mask_background=True)
    frames = list(read_video(path, 10, portrait_fit=True))
    candidates = {}
    for i in range(0, len(frames), 8):
        chunk = frames[i:i + 8]
        for (t, image), boxes in zip(chunk, pose.batch([im for _, im in chunk])):
            tracks = tracker.update(t, boxes)
            ranked = pairs.step(t, tracks)
            roi_nat.update(t, image, tracks, ranked)
            roi_msk.update(t, image, tracks, ranked)
            for d in ranked:
                if len(d.history) < 9 or d.distance > 3:
                    continue
                x2a = tensor(d.history)
                if (x2a[2] > 0.25).mean(axis=(0, 1)).min() < 0.16:
                    continue
                uni_nat = roi_nat.sample_uniform(d.key, t, frames=16, window=3.2)
                uni_msk = roi_msk.sample_uniform(d.key, t, frames=16, window=3.2)
                seg_nat = roi_nat.sample_segments(d.key, t, segments=4, per_segment=3, window=4.0)
                if uni_nat is None or uni_msk is None or seg_nat is None:
                    continue
                priority = min(d.impulse, 8) + 2 / (d.distance + 0.4) + len(d.history) * 0.15
                candidates.setdefault(d.key, []).append((
                    priority, t, x2a,
                    np.round(uni_nat * 255).astype(np.uint8),
                    np.round(uni_msk * 255).astype(np.uint8),
                    np.round(seg_nat * 255).astype(np.uint8),
                ))
    if not candidates:
        return []
    key = max(candidates, key=lambda k: sum(r[0] for r in candidates[k]))
    best = []
    for _, t, x2a, un, um, sn in sorted(candidates[key], key=lambda r: -r[0]):
        if all(abs(t - prev[0]) >= 0.5 for prev in best):
            best.append((t, x2a, un, um, sn))
        if len(best) == 3:
            break
    return best


def build_roi_corpus(force=False):
    rows = load()
    manifest_sha = sha(DATA / "manifest.csv")
    meta_path = ROI_CORPUS.with_suffix(".json")
    if not force and ROI_CORPUS.is_file() and meta_path.is_file():
        info = json.loads(meta_path.read_text("utf-8"))
        if info.get("manifest") == manifest_sha:
            return ROI_CORPUS, info
    leaks = check_split_leakage(rows)
    if leaks:
        raise ValueError(f"Phát hiện {len(leaks)} cặp rò rỉ dHash giữa các tập")
    cv2.setNumThreads(1)
    pose = Pose()
    x2a_list, un_list, um_list, seg_list = [], [], [], []
    y_list, g_list, sp_list, vis_list = [], [], [], []
    for i, row in enumerate(rows):
        windows = extract_video_rois(DATA / row["file"], pose)
        for _, x2a, un, um, sn in windows:
            x2a_list.append(x2a)
            un_list.append(un)
            um_list.append(um)
            seg_list.append(sn)
            y_list.append(row["y"])
            g_list.append(row["group"])
            sp_list.append(row["split"])
            vis_list.append(joint_visibility(x2a))
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(f"[ROI] {i + 1}/{len(rows)} videos -> {len(y_list)} windows", flush=True)
    if len(Counter(zip(sp_list, y_list))) != 6:
        raise ValueError("Có tập thiếu một trong hai nhãn khi trích xuất ROI")
    tmp = ROI_CORPUS.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        x2a=np.stack(x2a_list),
        x_vmae=np.stack(un_list),
        x_vmae_masked=np.stack(um_list),
        x_seg4=np.stack(seg_list),
        y=np.asarray(y_list, dtype=np.int64),
        group=np.asarray(g_list),
        split=np.asarray(sp_list),
        vis=np.asarray(vis_list, dtype=np.float32),
    )
    tmp.replace(ROI_CORPUS)
    info = dict(
        manifest=manifest_sha,
        dhash_leaks=0,
        windows=len(y_list),
        splits={k: int(v) for k, v in Counter(sp_list).items()},
        scenes={sp: len({g for g, s in zip(g_list, sp_list) if s == sp})
                for sp in ("train", "val", "test")},
    )
    write_report(meta_path, info)
    return ROI_CORPUS, info


def scene_metrics(y, probs, groups, threshold=0.5):
    keys = np.unique(groups)
    true = np.array([y[groups == k][0] for k in keys])
    mean = np.array([probs[groups == k].mean() for k in keys])
    return dict(window=metrics(y, probs, threshold), scene=metrics(true, mean, threshold))


def augment_rgb(batch_t, rng):
    # Deterministic horizontal flip + mild brightness/contrast jitter on float [0, 1] tensors.
    if rng.random() < 0.5:
        batch_t = batch_t.flip(-1)
    gain = float(0.9 + 0.2 * rng.random())
    bias = float(-0.05 + 0.10 * rng.random())
    return (batch_t * gain + bias).clamp(0.0, 1.0)


@torch.inference_mode()
def predict_tier2b(model, arr_uint8, device, batch_size=2, *, take_k1=False):
    model.eval()
    probs = []
    for i in range(0, len(arr_uint8), batch_size):
        chunk = arr_uint8[i:i + batch_size]
        if take_k1:
            # Pick center/peak slot (index 1 of 3) to simulate 1-frame-per-segment (1 FPS).
            chunk = chunk[:, :, 1:2]
        x = torch.from_numpy(chunk).to(device=device, dtype=torch.float32) / 255.0
        p = model(x).softmax(1)[:, 1].cpu().numpy()
        probs.append(p)
    out = np.concatenate(probs)
    if not np.isfinite(out).all():
        raise ValueError("Điểm Tầng 2B không hữu hạn")
    return out


def train_tier2b(kind, x_train, y_train, x_val, y_val, g_val, *,
                 seed=731, epochs=12, lr=3e-4, batch_size=2, grad_accum=8,
                 per_segment=3, take_k1=False, device="cuda"):
    model = build_tier2b(kind, seed=seed, per_segment=per_segment, dropout=0.3, device=device)
    model.grad_checkpoint = True
    labels_t = torch.as_tensor(y_train, dtype=torch.long, device=device)
    counts = labels_t.bincount().float().clamp_min(1.0)
    class_w = counts.sum() / (2.0 * counts)
    loss_fn = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    rng = np.random.default_rng(seed)
    best_rank = (-1.0, -1.0, 0)
    best_state = None
    best_epoch = 0
    best_val = None
    history = []
    n = len(y_train)
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        steps = 0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            chunk = x_train[idx]
            if take_k1:
                chunk = chunk[:, :, 1:2]
            xb = torch.from_numpy(chunk).to(device=device, dtype=torch.float32) / 255.0
            xb = augment_rgb(xb, rng)
            yb = labels_t[idx]
            loss = loss_fn(model(xb), yb) / grad_accum
            loss.backward()
            losses.append(float(loss.detach()) * grad_accum)
            steps += 1
            if steps % grad_accum == 0 or start + batch_size >= n:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        val_probs = predict_tier2b(model, x_val, device, batch_size=batch_size, take_k1=take_k1)
        val_stats = scene_metrics(y_val, val_probs, g_val)
        sc = val_stats["scene"]
        balanced = (sc["recall"] + 1.0 - sc["fpr"]) / 2.0
        row = dict(epoch=epoch, loss=round(float(np.mean(losses)), 4),
                   val_f1=round(sc["f1"], 4), balanced_accuracy=round(balanced, 4))
        history.append(row)
        rank = selection(row)
        if rank > best_rank:
            best_rank = rank
            best_epoch = epoch
            best_val = val_stats
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.grad_checkpoint = False
    model.eval()
    return model, dict(seed=seed, best_epoch=best_epoch, epochs=epochs,
                       val=best_val, history=history)


def tune_alpha(p2a_val, p2b_val, y_val, g_val, vis_val):
    best_alpha, best_rank = 0.5, (-1.0, -1.0, 0.0)
    for alpha in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        fused = np.array([
            fuse_scores(a, b, alpha, visibility=float(v))
            for a, b, v in zip(p2a_val, p2b_val, vis_val)
        ])
        st = scene_metrics(y_val, fused, g_val)["scene"]
        bal = (st["recall"] + 1.0 - st["fpr"]) / 2.0
        rank = (bal, st["f1"], alpha)
        if rank > best_rank:
            best_rank = rank
            best_alpha = alpha
    return best_alpha


@torch.inference_mode()
def benchmark_model_latency(model, sample_tensor, device, runs=20):
    model.eval()
    x = sample_tensor.to(device)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        _ = model(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t0 = perf_counter()
        _ = model(x)
        torch.cuda.synchronize()
        times.append((perf_counter() - t0) * 1000)
    arr = np.array(times)
    return dict(
        mean_ms=round(float(arr.mean()), 2),
        p50_ms=round(float(np.percentile(arr, 50)), 2),
        p95_ms=round(float(np.percentile(arr, 95)), 2),
        peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        params=int(sum(p.numel() for p in model.parameters())),
    )


def run_ablation(seed=731, epochs=12, force_corpus=False):
    corpus_path, corpus_info = build_roi_corpus(force=force_corpus)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(corpus_path, allow_pickle=False) as ds:
        x2a = ds["x2a"]
        x_vmae = ds["x_vmae"]
        x_vmae_m = ds["x_vmae_masked"]
        x_seg4 = ds["x_seg4"]
        y = ds["y"]
        group = ds["group"]
        split = ds["split"]
        vis = ds["vis"]

    tr, va, te = split == "train", split == "val", split == "test"

    # A1: DyadGCN-Lite (V2 and V3) on identical windows
    gcn_v2 = load_model(V2, device=device)
    gcn_v3 = load_model(V3, device=device)
    with torch.inference_mode():
        p2a_val = torch.cat([gcn_v3(torch.from_numpy(x2a[va][i:i + 16]).to(device)).softmax(1)[:, 1]
                             for i in range(0, va.sum(), 16)]).cpu().numpy()
        p2a_test = torch.cat([gcn_v3(torch.from_numpy(x2a[te][i:i + 16]).to(device)).softmax(1)[:, 1]
                              for i in range(0, te.sum(), 16)]).cpu().numpy()
        p2a_v2_test = torch.cat([gcn_v2(torch.from_numpy(x2a[te][i:i + 16]).to(device)).softmax(1)[:, 1]
                                 for i in range(0, te.sum(), 16)]).cpu().numpy()
    lat_a1 = benchmark_model_latency(gcn_v3, torch.zeros((1, 7, 48, 17, 2)), device)
    a1_test = scene_metrics(y[te], p2a_test, group[te])
    a1_v2_test = scene_metrics(y[te], p2a_v2_test, group[te])
    print("A1 (DyadGCN-Lite V3) test scene:", a1_test["scene"], flush=True)

    # A2a: VideoMAE-v2-Small (seed, from scratch, natural ROI +25%)
    print(f"\nTraining A2a VideoMAE-v2-Small (seed={seed}, epochs={epochs})...", flush=True)
    vmae_model, vmae_fit = train_tier2b(
        "videomae_v2_small", x_vmae[tr], y[tr], x_vmae[va], y[va], group[va],
        seed=seed, epochs=epochs, device=device,
    )
    p_vmae_val = predict_tier2b(vmae_model, x_vmae[va], device)
    p_vmae_test = predict_tier2b(vmae_model, x_vmae[te], device)
    a2a_test = scene_metrics(y[te], p_vmae_test, group[te])
    lat_a2a = benchmark_model_latency(vmae_model, torch.zeros((1, 3, 16, 224, 224)), device)
    alpha_vmae = tune_alpha(p2a_val, p_vmae_val, y[va], group[va], vis[va])
    p_a3a_test = np.array([fuse_scores(a, b, alpha_vmae, visibility=float(v))
                           for a, b, v in zip(p2a_test, p_vmae_test, vis[te])])
    a3a_test = scene_metrics(y[te], p_a3a_test, group[te])
    VIDEOMAE_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        kind="videomae_v2_small", seed=seed, alpha=alpha_vmae,
        corpus_sha=sha(corpus_path), release=False, from_scratch=True,
        val=vmae_fit["val"], best_epoch=vmae_fit["best_epoch"],
        state_dict={k: v.cpu() for k, v in vmae_model.state_dict().items()},
    ), VIDEOMAE_CKPT)
    print("A2a VideoMAE test scene:", a2a_test["scene"], "A3a fused:", a3a_test["scene"], "alpha:", alpha_vmae, flush=True)
    del vmae_model
    torch.cuda.empty_cache()

    # A2b (k=3): ViT-Small 4 segments x 3 frames (seed, from scratch, natural ROI +25%)
    print(f"\nTraining A2b ViT-Small 4-seg k=3 (seed={seed}, epochs={epochs})...", flush=True)
    vit3_model, vit3_fit = train_tier2b(
        "vit_small_seg4", x_seg4[tr], y[tr], x_seg4[va], y[va], group[va],
        seed=seed, epochs=epochs, per_segment=3, take_k1=False, device=device,
    )
    p_vit3_val = predict_tier2b(vit3_model, x_seg4[va], device, take_k1=False)
    p_vit3_test = predict_tier2b(vit3_model, x_seg4[te], device, take_k1=False)
    a2b_k3_test = scene_metrics(y[te], p_vit3_test, group[te])
    lat_a2b_k3 = benchmark_model_latency(vit3_model, torch.zeros((1, 4, 3, 3, 224, 224)), device)
    alpha_vit3 = tune_alpha(p2a_val, p_vit3_val, y[va], group[va], vis[va])
    p_a3b_test = np.array([fuse_scores(a, b, alpha_vit3, visibility=float(v))
                           for a, b, v in zip(p2a_test, p_vit3_test, vis[te])])
    a3b_test = scene_metrics(y[te], p_a3b_test, group[te])
    torch.save(dict(
        kind="vit_small_seg4", per_segment=3, seed=seed, alpha=alpha_vit3,
        corpus_sha=sha(corpus_path), release=False, from_scratch=True,
        val=vit3_fit["val"], best_epoch=vit3_fit["best_epoch"],
        state_dict={k: v.cpu() for k, v in vit3_model.state_dict().items()},
    ), VIT_SEG4_CKPT)
    print("A2b(k=3) ViT-Seg4 test scene:", a2b_k3_test["scene"], "A3b fused:", a3b_test["scene"], "alpha:", alpha_vit3, flush=True)
    del vit3_model
    torch.cuda.empty_cache()

    # A2b (k=1): ViT-Small 4 segments x 1 frame (1 FPS comparison)
    print(f"\nTraining A2b ViT-Small 4-seg k=1 (seed={seed}, epochs={epochs})...", flush=True)
    vit1_model, vit1_fit = train_tier2b(
        "vit_small_seg4", x_seg4[tr], y[tr], x_seg4[va], y[va], group[va],
        seed=seed, epochs=epochs, per_segment=1, take_k1=True, device=device,
    )
    p_vit1_test = predict_tier2b(vit1_model, x_seg4[te], device, take_k1=True)
    a2b_k1_test = scene_metrics(y[te], p_vit1_test, group[te])
    lat_a2b_k1 = benchmark_model_latency(vit1_model, torch.zeros((1, 4, 1, 3, 224, 224)), device)
    print("A2b(k=1) ViT-Seg4 1FPS test scene:", a2b_k1_test["scene"], flush=True)
    del vit1_model
    torch.cuda.empty_cache()

    # A4: VideoMAE-v2-Small on masked-background ROI (natural vs blacked-out background)
    print(f"\nTraining A4 VideoMAE-v2-Small masked-bg (seed={seed}, epochs={epochs})...", flush=True)
    vmae_m_model, vmae_m_fit = train_tier2b(
        "videomae_v2_small", x_vmae_m[tr], y[tr], x_vmae_m[va], y[va], group[va],
        seed=seed, epochs=epochs, device=device,
    )
    p_vmae_m_test = predict_tier2b(vmae_m_model, x_vmae_m[te], device)
    a4_masked_test = scene_metrics(y[te], p_vmae_m_test, group[te])
    print("A4 (masked bg) VideoMAE test scene:", a4_masked_test["scene"], flush=True)
    del vmae_m_model
    torch.cuda.empty_cache()

    base_f1 = a1_test["scene"]["f1"]
    base_rec = a1_test["scene"]["recall"]
    gate_a3a = (a3a_test["scene"]["f1"] >= base_f1 + 0.02) and (a3a_test["scene"]["recall"] >= base_rec)
    gate_a3b = (a3b_test["scene"]["f1"] >= base_f1 + 0.02) and (a3b_test["scene"]["recall"] >= base_rec)

    report = dict(
        seed=seed,
        epochs=epochs,
        from_scratch=True,
        external_weights=False,
        corpus=corpus_info,
        latency_gtx1650=dict(A1_gcn=lat_a1, A2a_videomae=lat_a2a,
                             A2b_vit_seg4_k3=lat_a2b_k3, A2b_vit_seg4_k1=lat_a2b_k1),
        ablation=dict(
            A1_gcn_v3=a1_test,
            A1_gcn_v2=a1_v2_test,
            A2a_videomae_natural=dict(test=a2a_test, fit=vmae_fit),
            A2b_vit_seg4_k3=dict(test=a2b_k3_test, fit=vit3_fit),
            A2b_vit_seg4_k1=dict(test=a2b_k1_test, fit=vit1_fit),
            A3a_fused_videomae=dict(alpha=alpha_vmae, test=a3a_test),
            A3b_fused_vit_seg4_k3=dict(alpha=alpha_vit3, test=a3b_test),
            A4_videomae_masked_bg=dict(test=a4_masked_test, fit=vmae_m_fit),
        ),
        gate_ablation=dict(
            rule="F1 gain >= +0.02 and recall >= A1 on locked test",
            A3a_passed=bool(gate_a3a),
            A3b_passed=bool(gate_a3b),
            default_tier2b_enabled=False,
        ),
    )
    write_report(ABLATION_REPORT, report)
    print("\n=== ABLATION SUMMARY ===", flush=True)
    print(json.dumps(dict(latency=report["latency_gtx1650"], gate=report["gate_ablation"]), indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--force-corpus", action="store_true")
    args = parser.parse_args()
    run_ablation(seed=args.seed, epochs=args.epochs, force_corpus=args.force_corpus)
