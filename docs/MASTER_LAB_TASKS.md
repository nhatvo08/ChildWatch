# MASTER_LAB_TASKS.md — Lộ Trình 6 EPIC & Cổng Nghiệm Thu (ChildWatch Full Config A)

Tài liệu phân rã toàn bộ dự án thành **EPIC-00 → EPIC-06** ứng với **Prompt 0 → Prompt 9**, khóa rõ ranh giới phụ trách giữa `neon high` và `helium high`, cấu hình phần cứng huấn luyện và tiêu chí nghiệm thu thực đo.

---

## 1. Hồ Sơ Phần Cứng Huấn Luyện (Chọn Đúng Theo Máy)

| Thông số | Hồ sơ A — PC Lab RTX 5090 (32 GB VRAM) | Hồ sơ B — Laptop/PC GPU 8 GB (VD: RTX 4060, 16 GB RAM) |
| :--- | :--- | :--- |
| **PyTorch Wheel** | `pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/cu128` (Blackwell `sm_120`) | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` (Ada `sm_89`) |
| **AMP & Bộ nhớ** | `torch.amp.autocast('cuda', dtype=torch.bfloat16)` | `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler` + Gradient Checkpointing |
| **VideoMAE-v2-Small** | `batch_size=16`, `grad_accum=1`, `num_workers=4` | `batch_size=4`, `grad_accum=4` (effective 16), `num_workers=2`, `persistent_workers=False` |
| **Bảo vệ ổ `C:`** | Đặt `HF_HOME` và `TORCH_HOME` về `<repo>/.cache/` | Đặt `HF_HOME` và `TORCH_HOME` về `<repo>/.cache/` |

---

## 2. Phân Rã Chi Tiết 6 EPIC + Bước Khởi Tạo (EPIC-00)

### EPIC-00 — Khôi phục Monorepo, SSOT Docs & Lõi AI (`Prompt 0` — `neon high`)
- **Mục tiêu:** Dọn dẹp file legacy bản Lite và nhánh multi-server cũ; bảo toàn 3 spec Config A (`00_*`, `01_*`, `03_*`) trong `docs/specs/`; dựng đầy đủ file nền `GEMINI.md`, `AGENTS.md`, `README.md`, `.gitignore`, `.agents/`, `docs/`, `configs/`, `backend/` lõi (`privacy_blur.py`, `dyad_tracker.py`, `co_walking_veto.py`, `config.py`, `main.py`), `training/`, `frontend/README.md`, `deploy/jetson/`.
- **Nghiệm thu:** `sync_project_state.py --stamp` (exit code 0, 0 vi phạm từ cấm) và `session_brief.py` (exit code 0).

### EPIC-01 — 6 Bộ CCTV Sạch, Lọc Trùng 0% Leakage & Clip Demo (`Prompt 1` — `neon high`)
- **Phạm vi file:** `training/scripts/download_all.py`, `training/scripts/dedup_audit.py`.
- **Chi tiết:**
  - Đặt `HF_HOME` & `TORCH_HOME` về `<repo>/.cache/`, xóa file nén tạm sau giải nén.
  - Kéo pretrained weights (`yolo26s-pose.pt`, `yunet_mit.onnx`, cache `OpenGVLab/VideoMAE2-Small` `ViT-Small`).
  - Kéo 6 bộ CCTV sạch: `rwf2000`, `airtlab`, `surv_fight`, `rlvs_clean` (bỏ qua sạch nếu thiếu `kaggle.json`), `unidatapro_cross_test` (100% `cross_test`), `gmdcsa24_fall` (Kênh F).
  - Dedup SHA-256 + pHash/dHash streaming, nhóm theo `source_stem` đảm bảo **0% leakage** giữa `train / val / locked_test`, kiểm đọc 100% video bằng OpenCV, xuất `datasets/dataset_manifest.json` kèm SHA-256 của `locked_test`.
  - Trích 6–9 clip mẫu đa kịch bản (đánh thật, đùa giỡn, té ngã) sang `runtime/demo_clips/`.

### EPIC-02 — Huấn Luyện Dual-Stream & Occlusion-Gated Fusion (`Prompt 2 & 3` — `neon high`)
- **EPIC-02a (`Prompt 2`):** `training/scripts/extract_pose_cache.py`, `training/scripts/train_2a_dyadgcn.py`.
  - Trích 17 khớp `YOLO26s-pose` (`672×384`, không letterbox, resumable `.npz`) + `DyadTube(min_id, max_id)`.
  - Train `DyadGCN-Lite` (~1.64M params, cửa sổ 3.2s), lưu `models/checkpoints/dyadgcn_lite_best.pt` và `runtime/train_2a_metrics.json`.
- **EPIC-02b (`Prompt 3`):** `training/scripts/train_2b_videomae_small.py`, `training/scripts/train_fusion.py`.
  - Fine-tune `VideoMAE-v2-Small` (`ViT-Small`, `16×224×224`, AMP + Gradient Checkpointing + `--resume`), vòng 2 Hard-Negative Mining tập trung `airtlab` đùa giỡn.
  - Khớp **Occlusion-Gated Fusion** + Temperature Scaling + 2 chế độ ngưỡng (`Best-F1` và `Low-FPR <= 4%`) **hoàn toàn trên Val**; lưu `models/onnx/fusion_config.json`.
  - Chấm điểm **1 lần duy nhất** trên `locked_test` và `cross_test` (`UniDataPro`), xuất `runtime/benchmark_results.json`.

### EPIC-03 — Xuất 4 File ONNX Chuẩn Jetson & Parity Check (`Prompt 4` — `neon high`)
- **Phạm vi file:** `training/scripts/export_jetson_onnx.py`, `training/scripts/run_train_all.ps1`.
- **Chi tiết:**
  - Xuất 4 file ONNX (opset 17) vào `models/onnx/`: `pose_672x384.onnx` (batch 1..3), `dyadgcn_lite.onnx` (batch 1..3), `videomae_v2_small.onnx` (batch 1), `yunet_mit.onnx`.
  - Sinh `models/onnx/SHA256SUMS`, hỗ trợ `--verify-pack` trên Windows PowerShell.
  - Kiểm sai số ONNXRuntime vs PyTorch trên 100 mẫu thật (`< 0.01` xác suất, `< 1–2 px` tọa độ), xuất `runtime/onnx_parity_report.json`.
  - Tạo `training/scripts/run_train_all.ps1` chạy nối chuỗi tự động + ghi `runtime/train_run.log`.

### EPIC-04 — Backend Runtime & Training Studio APIs (`Prompt 5` — `neon high`, `Prompt 6` — `helium high`)
- **EPIC-04a (`Prompt 5`, `neon high`):** `models.py`, `db.py`, `pipeline.py`, `api/stream.py`, `api/events.py`, `main.py`, `test_stream_events.py`.
  - Worker 1-Cam hỗ trợ `rtsp / webcam / video_file`, tự chọn TensorRT → ONNXRuntime CUDA → PyTorch/CPU + chế độ Smoke-Test Fallback.
  - Đủ Tầng 0–3, Fast-Path 3 keyframes `< 150 KB` (`<= 3.0s`), Async MP4 6s hạ ưu tiên CPU đa nền tảng, SQLite queue + auto-purge 30 ngày.
- **EPIC-04b (`Prompt 6`, `helium high` với review của `neon high`):** `job_runner.py`, `api/training.py`, `test_training_api.py`.
  - Subprocess non-blocking dùng `sys.executable`, 6 routes `/api/v1/training/*`, toàn bộ `pytest -v` pass 100%.

### EPIC-05 — Frontend Next.js Static Export (`Prompt 7 & 8` — `helium high`, `neon high` duyệt)
- **EPIC-05a (`Prompt 7`):** Khung Next.js App Router (`output: 'export'` → `frontend/out/`), `types.ts` khớp 1:1 `snake_case`, màn hình `/` và `/events` 100% tiếng Việt tự nhiên cho giám thị, 0% chữ kỹ thuật, phong cách Warm Editorial Cream / Architectural Graphite.
- **EPIC-05b (`Prompt 8`):** Màn hình `/training` gọn sạch hiển thị đủ thông số kiểm tra từ dữ liệu thật (`benchmark_results.json`), không số giả; kiểm chứng mở đủ 3 trang qua `uvicorn backend.app.main:app` tại `:8000`.

### EPIC-06 — Kiểm Toán E2E, Đóng Gói Runtime & Gate 1 Jetson (`Prompt 9` — `neon high`)
- **Phạm vi file:** `deploy/jetson/package_for_jetson.py`, `deploy/jetson/systemd/safecam.service`, `deploy/jetson/README.md`, `docs/project_manifest.json`.
- **Chi tiết:**
  - Chạy E2E trên máy phát triển (pytest + npm build + quét từ cấm UI `/` và `/events` + chạy thử clip đánh thật & đùa giỡn).
  - Đóng gói bản runtime nhẹ (chỉ gồm `backend/`, `configs/`, `deploy/jetson/`, `frontend/out/`, `models/onnx/`) kèm `SHA256SUMS`.
  - Hoàn thiện hướng dẫn & service chạy Gate 1 trên Jetson Orin Nano 8GB Super 25W (`RAM < 5.5 GB`, `SoC < 80°C`, `Fast-Path p95 <= 3.0s`).

---

## 3. Lối Tắt Lấy Demo Sớm

Khi cần bản Demo chạy thông luồng sớm trên PC/Laptop trước khi hoàn tất huấn luyện 2A/2B:
1. Chạy `Prompt 0` → `Prompt 1` → `Prompt 5` (chế độ Smoke-Test Fallback: Pose + Double Face Blur) → `Prompt 7`.
2. Sau khi có Web UI + live MJPEG + làm mờ mặt + WebSocket + SQLite hoạt động, tiếp tục `Prompt 2` → `Prompt 3` → `Prompt 4` → `Prompt 6` → `Prompt 8` → `Prompt 9`.
