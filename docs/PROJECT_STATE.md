# PROJECT_STATE.md — Trạng Thái Dự Án ChildWatch (Tự Động Sinh)

> **CẢNH BÁO:** File này được sinh tự động bởi `.agents/skills/project-sync-keeper/scripts/sync_project_state.py` từ `docs/project_manifest.json` và trạng thái đĩa thực tế. **KHÔNG SỬA TAY FILE NÀY.**

## 1. Thông Tin Chung & Ranh Giới Kiến Trúc

- **Dự án:** ChildWatch (SafeCam AI) — `Full Config A`
- **Phiên bản:** `2.0.0`
- **Thiết bị đích:** NVIDIA Jetson Orin Nano 8GB Super (25W, headless multi-user.target, SSD M.2 NVMe)
- **Camera & FPS:** 1 Camera @ 12 FPS (1 FPS hibernate via MediaMTX + NVDEC)
- **Dual-Stream bắt buộc:** `YOLO26s-pose (672x384, 16:9 no-letterbox) + IoU tracking + DyadTube + Top-12 S_prio` → `DyadGCN-Lite (~1.49M params, 3.2s window)` + `VideoMAE-v2-Small (ViT-Small ~21.88M params, 16x224x224, Semaphore=1)`
- **Bảo vệ quyền riêng tư:** `YUNET_MIT_UNION_POSE_HEAD`, tự xóa sau `30` ngày, `audio_enabled=False`, `weapon_W=False`
- **Lần đồng bộ SSOT cuối:** `2026-12-30T09:15:37Z`
- **Kiểm toán từ cấm (5 file lõi):** `PASS (0 vi phạm)`

## 2. Tiến Độ Các EPIC (Nguồn: `docs/project_manifest.json`)

| EPIC | Prompt | Mục tiêu | Phụ trách | Trạng thái | Nhãn kiểm chứng | Ghi chú thực đo |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EPIC-00` | `Prompt 0` | Khôi phục Monorepo, SSOT Docs, Config A & Lõi AI Backend | `neon high` | `done` | `ĐÃ ĐO THẬT` | Đã nén bản cũ vào _legacy_archive/childwatch_legacy_37b89b7.zip (kiểm 2x PASS), giữ 3 spec Config A, cài đặt .venv đầy đủ, chạy pytest test_core_foundation.py (5/5) + sync_project_state.py --check + session_brief.py PASS 2 lần liên tiếp. |
| `EPIC-01` | `Prompt 1` | Tải 6 bộ CCTV sạch, lọc trùng SHA-256/pHash (0% leakage) & tạo demo clips | `neon high` | `done` | `ĐÃ ĐO THẬT` | download_all.py (exit 0) + dedup_audit.py quét 2,815 -> 2,670 clip (train=1757, val=377, locked_test=377, cross_test=5, fall_calib=154), 9 clip demo. LƯU Ý KIỂM TOÁN (30/12/2026): bản manifest cũ còn 83/282 clip rwf2000 trong locked_test trùng source_stem với train; đã vá dedup_audit.py, extract_pose_cache.py, train_2a_dyadgcn.py và train_fusion.py — chờ chạy lại đợt train sạch. |
| `EPIC-02a` | `Prompt 2` | Trích Pose Cache (YOLO26s-pose 672x384) & Train Nhánh 2A DyadGCN-Lite | `neon high` | `done` | `ĐÃ ĐO THẬT` | extract_pose_cache.py (2,516/2,516 .npz, 1,619 pair_hits) + train_2a_dyadgcn.py (35 epochs, 1,488,658 params): best Val F1=0.7115, Recall=0.9184, Precision=0.5806, ROC-AUC=0.6631; kiểm chứng 2 lần PASS. |
| `EPIC-02b` | `Prompt 3` | Train Nhánh 2B VideoMAE-v2-Small + Hard-Negative Mining & Occlusion-Gated Fusion | `neon high` | `done` | `ĐÃ ĐO THẬT` | VideoMAE-v2-Small (21.88M params, peak VRAM 811.51 MB trên GTX 1650) + HNM (105 hard-neg) + Occlusion-Gated Fusion (khớp trên Val). Locked Test cũ (377 clips, lưu ý có rò rỉ source_stem rwf2000 cần chấm lại sau đợt train sạch): Best-F1 Acc=96.55%, F1=96.64%, P=97.91%, R=95.41%, FPR=2.21%, AUC=0.9888; Low-FPR Acc=95.23%, F1=95.21%, FPR=0.55%. |
| `EPIC-03` | `Prompt 4` | Xuất 4 file ONNX (opset 17), SHA256SUMS, Parity < 0.01 & run_train_all.ps1 | `neon high` | `done` | `ĐÃ ĐO THẬT` | Xuất đủ 4 ONNX opset 17 vào models/onnx/ (pose 39.6 MB, dyadgcn 5.7 MB, videomae_v2_small 85.8 MB, yunet 0.22 MB) + SHA256SUMS; Parity PASS (dyadgcn 100 mẫu max_diff=0.0, videomae 100 mẫu max_diff=4e-6, pose 74 mẫu mean_px=0.0); --verify-pack PASS 2 lần. |
| `EPIC-04a` | `Prompt 5` | Backend Core: Schema, SQLite Queue, Pipeline 1-Cam & 10 Stream/Event Routes | `neon high` | `done` | `ĐÃ ĐO THẬT` | pytest -v backend/tests/test_stream_events.py + test_core_foundation.py PASS 2 lần liên tiếp (7/7 -> 13/13); keyframes < 150KB, Async MP4, WS /ws/live, SQLite 30d purge PASS. |
| `EPIC-04b` | `Prompt 6` | Backend Training Studio APIs (job_runner.py + 6 routes /api/v1/training/*) | `helium high` | `done` | `ĐÃ ĐO THẬT` | pytest -v backend/tests/test_training_api.py (và toàn bộ 13/13 tests) PASS 2 lần liên tiếp (exit 0). |
| `EPIC-05a` | `Prompt 7` | Frontend Next.js Static Export & Màn hình Vận hành / và /events | `helium high` | `done` | `ĐÃ ĐO THẬT` | Next.js 15.5.31 typecheck + npm run build PASS 2 lần (0 lỗi TS); test_zero_tech_jargon_in_operator_pages & test_fastapi_serves_all_three_static_pages PASS 2 lần. |
| `EPIC-05b` | `Prompt 8` | Frontend Trang /training Gọn Sạch & Xác nhận Serving qua FastAPI :8000 | `helium high` | `done` | `ĐÃ ĐO THẬT` | Trang /training build tĩnh ra frontend/out/training/index.html, hiển thị trống trung thực khi chưa có benchmark_results.json, phục vụ HTTP 200 qua FastAPI PASS 2 lần. |
| `EPIC-06` | `Prompt 9` | Kiểm toán E2E, Đóng gói Gọn nhẹ & Triển khai Gate 1 Jetson Orin Nano 8GB 25W | `neon high` | `done` | `CHƯA KIỂM CHỨNG TRÊN JETSON` | ĐÃ ĐO THẬT trên máy dev (kiểm thử 2 lần PASS): pytest 14/14 (gồm chạy clip thật demo_fight_01 & demo_playful_01 chế độ dual_stream_onnx, 0 từ cấm UI, static serving /, /events/, /training/), npm run build (Next 15.5.31), --verify-pack, package_for_jetson.py tạo runtime/jetson_bundle/childwatch_jetson_runtime.tar.gz + SHA256SUMS, safecam.service. Phần Gate 1 25W/TensorRT/tegrastats trên bo mạch thật: CHƯA KIỂM CHỨNG TRÊN JETSON. |
| `EPIC-07` | `ChildWatch v2` | Vận hành một camera, tài khoản, phân ca, báo cáo BGH và học gợi ý có duyệt | `neon high` | `in_progress` | `ĐÃ ĐO THẬT` | Windows, commit 1a5caa9. pytest -v backend/tests 34/34 × 3, typecheck và Next build × 3, 5 trang ở 3 kích thước, verify-pack và gói Jetson × 3, mã thoát 0. Phát trọn 3 clip × 3 vòng, còn 2/3 phiếu vàng nhầm ở clip đùa giỡn. Ngày 29/12/2026 trên máy phát triển: HTTPS tới đầu nhận thử trên IP Wi-Fi cùng máy đạt, pytest -v backend/tests 64/64, build và typecheck đạt, node frontend/tests/lan-smoke.cjs đạt 8/8 nhóm, mã thoát 0. Desktop Chrome, Pixel 7 và iPhone 15 mô phỏng Chromium mở đúng phiếu và Đã nhận. Xem frontend/README.md. CHƯA KIỂM CHỨNG TRÊN JETSON, ntfy và thiết bị thật khi khóa máy, p95 qua LAN trường. Chưa có dữ liệu theo dõi 7 và 14 ngày tại trường. |
| `EPIC-08` | `Vận hành một camera` | Clip bạo lực 8 giây trước và 7 giây sau mốc bắt đầu, báo vào vùng cấm, admin xem riêng và Dạy camera | `neon high` | `in_progress` | `ĐÃ ĐO THẬT` | Windows: đã hoàn thiện các tối ưu runtime (Grabber + điều tốc 4 nấc FPS, Pose FP32 trên GTX 1650 + Hungarian tracker, DyadTracker chuẩn pose_time, Che mặt Option A, worker nền 2B + LUT, Veto Safety-First, tách scrypt/event-loop/trần client & LiveProvider). Ngày 30/12/2026: pytest -q backend/tests đạt 107/107 (exit 0), --verify-pack 4/4 ONNX PASS (exit 0), frontend typecheck & Next build PASS (exit 0). Đã đo TensorRT 10.8 trên GTX 1650, 4/4 engine chạy FP16 hỗn hợp (xem docs/KIEM_THU_TENSORRT_1CAM.md); demo_playful_01 còn báo vàng nhầm. Các gói runtime cũ trong runtime/ đã dọn, cần dựng lại bằng package_for_jetson.py trước khi chuyển sang bo mạch. CHƯA KIỂM CHỨNG TRÊN JETSON, chưa có số đo khi khóa màn hình hoặc p95 trên LAN thật. |

## 3. Kiểm Kê Thực Tế Trên Đĩa (Disk Inventory)

- **Tài liệu Specs Config A giữ lại (`docs/specs/`):** 1 file (`03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md`)
- **Dataset Manifest (`datasets/dataset_manifest.json`):** `CÓ`
- **Clip mẫu demo (`runtime/demo_clips/`):** `9` file
- **Benchmark thật (`runtime/benchmark_results.json`):** `CÓ`
- **SQLite Queue (`runtime/events_queue.db`):** `CÓ`
- **Frontend Static Export (`frontend/out/index.html`):** `ĐÃ BUILD`

### 3.1. Mô Hình ONNX & TensorRT FP16

| Model ONNX (`models/onnx/`) | Hiện diện | TensorRT Engine (`models/trt/`) | Hiện diện |
| :--- | :---: | :--- | :---: |
| `pose_672x384.onnx` | `CO` | `pose_672x384_fp16.engine` | `CHUA` |
| `dyadgcn_lite.onnx` | `CO` | `dyadgcn_lite_fp16.engine` | `CHUA` |
| `videomae_v2_small.onnx` | `CO` | `videomae_v2_small_fp16.engine` | `CHUA` |
| `yunet_mit.onnx` | `CO` | `yunet_mit_fp16.engine` | `CHUA` |

### 3.2. Trạng Thái Mô-đun Backend, Training & Jetson Deploy

| Nhóm | Đường dẫn | Hiện diện |
| :--- | :--- | :---: |
| Backend | `backend/pyproject.toml` | `CO` |
| Backend | `backend/app/main.py` | `CO` |
| Backend | `backend/app/core/config.py` | `CO` |
| Backend | `backend/app/core/models.py` | `CO` |
| Backend | `backend/app/core/db.py` | `CO` |
| Backend | `backend/app/core/job_runner.py` | `CO` |
| Backend | `backend/app/ai/privacy_blur.py` | `CO` |
| Backend | `backend/app/ai/dyad_tracker.py` | `CO` |
| Backend | `backend/app/ai/co_walking_veto.py` | `CO` |
| Backend | `backend/app/ai/pipeline.py` | `CO` |
| Backend | `backend/app/api/stream.py` | `CO` |
| Backend | `backend/app/api/events.py` | `CO` |
| Backend | `backend/app/api/training.py` | `CO` |
| Training | `training/scripts/download_all.py` | `CO` |
| Training | `training/scripts/dedup_audit.py` | `CO` |
| Training | `training/scripts/extract_pose_cache.py` | `CO` |
| Training | `training/scripts/train_2a_dyadgcn.py` | `CO` |
| Training | `training/scripts/train_2b_videomae_small.py` | `CO` |
| Training | `training/scripts/train_fusion.py` | `CO` |
| Training | `training/scripts/export_jetson_onnx.py` | `CO` |
| Training | `training/scripts/run_train_all.ps1` | `CO` |
| Deploy | `deploy/jetson/mediamtx.yml` | `CO` |
| Deploy | `deploy/jetson/02_build_trt_engines.sh` | `CO` |
| Deploy | `deploy/jetson/README.md` | `CO` |
| Deploy | `deploy/jetson/package_for_jetson.py` | `CO` |
| Deploy | `deploy/jetson/systemd/safecam.service` | `CO` |

## 4. Danh Mục 6 Bộ Dataset CCTV Sạch Chuẩn Hóa

| Mã Preset | Nguồn | Vai trò | Trạng thái |
| :--- | :--- | :--- | :--- |
| `rwf2000` | `HuggingFace: A1mal/RWF-2000-Dataset` | 2,000 CCTV clips (xương sống chính) | `audited_ready` |
| `airtlab` | `GitHub: airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos` | 350 clips đùa giỡn vs đánh thật (Hard-Negative Mining) | `audited_ready` |
| `surv_fight` | `GitHub: sayibet/fight-detection-surv-dataset` | ~300 CCTV góc giám sát | `audited_ready` |
| `rlvs_clean` | `Kaggle: mohamedmustafa/real-life-violence-situations-dataset` | Chọn lọc góc rộng/đời thực (tự bỏ qua sạch nếu thiếu kaggle.json) | `skipped_no_kaggle_token` |
| `unidatapro_cross_test` | `HuggingFace: UniDataPro/fight-detection-video` | 100% giữ riêng làm cross_test ngoài miền | `audited_ready` |
| `gmdcsa24_fall` | `GitHub: ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos` | Hiệu chuẩn Kênh F té ngã | `audited_ready` |

## 5. Ghi Chú Đồng Bộ

- Mọi số liệu đánh giá mô hình chỉ được hiển thị sau khi sinh thật từ `runtime/benchmark_results.json` (Zero-Fabrication).
- Các chỉ số bo mạch Jetson Orin Nano 8GB Super (25W, `tegrastats`, TensorRT FP16, Fast-Path p95) luôn giữ nhãn `CHƯA KIỂM CHỨNG TRÊN JETSON` cho tới khi chạy thật trên bo mạch.
