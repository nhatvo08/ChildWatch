# ANTIGRAVITY_HANDOFF.md — Bộ Prompt Chia Nhỏ (Prompt 1 → Prompt 9)

> **Quy tắc dùng:** Mở phiên chat mới sau mỗi 1–2 prompt để ngữ cảnh luôn sạch. Sau mỗi mốc hoàn thành, `neon high` bắt buộc cập nhật `docs/project_manifest.json`, chạy `python .agents/skills/project-sync-keeper/scripts/sync_project_state.py --stamp` và `git commit`.
> **Lối tắt Demo sớm:** `Prompt 1` → `Prompt 5` (Smoke-Test Fallback) → `Prompt 7`, sau đó quay lại `Prompt 2 → 4 → 6 → 8 → 9`.

---

## Prompt 1 — Kéo 6 bộ CCTV sạch, Lọc trùng & Tạo Clip Demo (`EPIC-01` — `neon high`)

```text
Đọc GEMINI.md, docs/PROJECT_STATE.md và docs/MASTER_LAB_TASKS.md (EPIC-01).
Phạm vi file duy nhất: training/scripts/download_all.py, training/scripts/dedup_audit.py.

Yêu cầu (viết 100% code đầy đủ, không TODO):
1. Nếu chạy Windows, tự đặt HF_HOME và TORCH_HOME về <repo>/.cache/ bên trong script để không đầy ổ C:. Xóa file nén tạm sau khi giải nén.
2. Tải pretrained weights về models/: yolo26s-pose.pt (Ultralytics), yunet_mit.onnx (OpenCV Zoo), và cache OpenGVLab/VideoMAE2-Small (ViT-Small, TUYỆT ĐỐI không tải ViT-Base).
3. Tải 6 bộ CCTV sạch (~3.000–4.500 clip) vào datasets/:
   - RWF-2000 (A1mal/RWF-2000-Dataset, HuggingFace)
   - AIRTLab (GitHub — đùa giỡn vs đánh thật)
   - Surveillance Fight (sayibet/fight-detection-surv-dataset, GitHub)
   - RLVS chọn lọc (Kaggle — tự kiểm tra kaggle.json trước; thiếu token thì ghi log và bỏ qua sạch sẽ, không crash)
   - UniDataPro/fight-detection-video (HuggingFace — giữ riêng 100% làm cross_test)
   - GMDCSA-24 (GitHub — giữ riêng hiệu chuẩn Kênh F té ngã)
4. Trong dedup_audit.py: kiểm băm SHA-256 + so khung pHash/dHash (xử lý streaming từng file), gom theo source_stem đảm bảo 0% rò rỉ giữa train/val/locked_test, xác nhận mở được 100% video bằng OpenCV, và xuất datasets/dataset_manifest.json kèm SHA-256 của locked_test.
5. Tự trích 6–9 clip mẫu đa kịch bản (đánh thật, đùa giỡn, té ngã) từ tập test sang runtime/demo_clips/ cho GET /api/v1/stream/samples.

Nghiệm thu bắt buộc: Chạy download_all.py và dedup_audit.py, báo lệnh + exit code + số clip thật từng split trong datasets/dataset_manifest.json, cập nhật project_manifest.json và chạy sync_project_state.py --stamp.
```

---

## Prompt 2 — Trích xuất Pose Cache & Train Nhánh 2A `DyadGCN-Lite` (`EPIC-02a` — `neon high`)

```text
Đọc GEMINI.md, docs/PROJECT_STATE.md và docs/MASTER_LAB_TASKS.md (EPIC-02, bước 1–2).
Phạm vi file duy nhất: training/scripts/extract_pose_cache.py, training/scripts/train_2a_dyadgcn.py.

Yêu cầu (viết 100% code đầy đủ, tự thích nghi RTX 5090 BF16 hoặc GPU 8GB FP16):
1. extract_pose_cache.py: Đọc datasets/dataset_manifest.json, đọc từng video dạng stream (giải phóng cv2.VideoCapture ngay), chạy YOLO26s-pose (672x384, không letterbox, FP16 batch=12) trích 17 khớp xương + ghép cặp DyadTube(min_id, max_id) lưu cache .npz vào datasets/pose_cache/ (tự bỏ qua clip đã cache để resume được).
2. train_2a_dyadgcn.py: Train Nhánh 2A DyadGCN-Lite (cửa sổ 3.2s, ~1.64M params, AMP, batch_size=32, num_workers=2, augmentation lật trái/phải + che khớp ngẫu nhiên 10–30%).
3. Lưu checkpoint tốt nhất theo Val F1 vào models/checkpoints/dyadgcn_lite_best.pt và xuất log Val vào runtime/train_2a_metrics.json (KHÔNG chạm locked_test).

Nghiệm thu bắt buộc: Chạy thật cả 2 script, báo lệnh + exit code + chỉ số Val thật (Loss, F1, Precision, Recall, FPR) từ runtime/train_2a_metrics.json.
```

---

## Prompt 3 — Train Nhánh 2B `VideoMAE-v2-Small`, Hard-Negative Mining & Fusion (`EPIC-02b` — `neon high`)

```text
Đọc GEMINI.md, docs/PROJECT_STATE.md và docs/MASTER_LAB_TASKS.md (EPIC-02, bước 3–5).
Phạm vi file duy nhất: training/scripts/train_2b_videomae_small.py, training/scripts/train_fusion.py.

Yêu cầu (viết 100% code đầy đủ, an toàn cho cả GPU 8GB lẫn RTX 5090):
1. train_2b_videomae_small.py: Fine-tune VideoMAE-v2-Small (ViT-Small, 16x224x224, TUYỆT ĐỐI không dùng ViT-Base):
   - Bật AMP + Gradient Checkpointing + hỗ trợ `--resume` từ videomae_v2_small_last.pt.
   - Mặc định an toàn cho 8GB VRAM (`--batch-size 4 --grad-accum 4 --num-workers 2`, trên RTX 5090 có thể truyền `--batch-size 16 --grad-accum 1`).
   - Freeze backbone 3–5 epoch đầu, unfreeze 12–20 epochs; lưu models/checkpoints/videomae_v2_small_best.pt.
2. Vòng 2 Hard-Negative Mining (HNM): lọc clip NON_FIGHT (đặc biệt AIRTLab đùa giỡn) bị đoán sai cao nhất trên Train, tăng trọng số và fine-tune thêm 5–6 epochs.
3. train_fusion.py: Khớp Occlusion-Gated Fusion + Temperature Scaling + 2 ngưỡng (Best-F1 và Low-FPR <= 4%) hoàn toàn trên Val; lưu models/onnx/fusion_config.json.
4. Chấm điểm 1 lần duy nhất trên locked_test và cross_test (UniDataPro) cho 2A đơn, 2B đơn và Dual-Stream Fusion; xuất runtime/benchmark_results.json (Accuracy, Precision, Recall, F1, ROC-AUC, FPR, Confusion Matrix).

Nghiệm thu bắt buộc: Báo lệnh + exit code + bảng số liệu thật đọc từ runtime/benchmark_results.json (Zero-Fabrication), cập nhật project_manifest.json và chạy sync_project_state.py --stamp.
```

---

## Prompt 4 — Xuất 4 File ONNX Chuẩn Jetson & Kiểm định Sai số (`EPIC-03` — `neon high`)

```text
Đọc GEMINI.md, docs/PROJECT_STATE.md và deploy/jetson/02_build_trt_engines.sh.
Phạm vi file duy nhất: training/scripts/export_jetson_onnx.py, training/scripts/run_train_all.ps1.

Yêu cầu (viết 100% code đầy đủ):
1. Xuất 4 file ONNX (opset 17, tương thích TensorRT FP16 trên Jetson Orin Nano 8GB) vào models/onnx/:
   - pose_672x384.onnx (batch động 1..3)
   - dyadgcn_lite.onnx (batch động 1..3)
   - videomae_v2_small.onnx (batch cố định 1)
   - yunet_mit.onnx (copy & verify)
2. Sinh SHA256SUMS trong models/onnx/, kiểm fusion_config.json, hỗ trợ cờ `--verify-pack` chạy được ngay trên Windows PowerShell.
3. Chạy kiểm định sai số ONNXRuntime vs PyTorch trên 100 mẫu thật (lệch xác suất < 0.01, tọa độ Pose < 1–2 px), lưu runtime/onnx_parity_report.json.
4. Tạo script training/scripts/run_train_all.ps1 chạy nối chuỗi tự động (extract_pose -> train_2a -> train_2b --resume -> train_fusion -> export_onnx -> sync_project_state) ghi log vào runtime/train_run.log.

Nghiệm thu bắt buộc: Chạy export_jetson_onnx.py và `--verify-pack`, báo exit code + sai số max từ runtime/onnx_parity_report.json, cập nhật project_manifest.json và chạy sync_project_state.py --stamp.
```

---

## Prompt 5 — Backend Core: Schema, SQLite, Pipeline 1-Cam & Stream/Event APIs (`EPIC-04a` — `neon high`)

```text
Đọc GEMINI.md, docs/PROJECT_STATE.md, docs/API_CONTRACT.md và configs/config.orin_nano_1cam.yaml.
Phạm vi file duy nhất: backend/app/core/models.py, backend/app/core/db.py, backend/app/ai/pipeline.py, backend/app/api/stream.py, backend/app/api/events.py, backend/app/main.py, backend/tests/test_stream_events.py.

Yêu cầu (viết 100% code đầy đủ, khớp 1:1 snake_case API_CONTRACT.md):
1. Tái sử dụng backend/app/ai/privacy_blur.py, dyad_tracker.py, co_walking_veto.py và đọc configs/zones/cam1_mask.json.
2. Dựng worker 1 camera hỗ trợ rtsp / webcam / video_file, tự chọn TensorRT (Jetson) -> ONNXRuntime CUDA -> PyTorch/CPU; có chế độ Smoke-Test Fallback (chạy Pose + DoubleFaceBlur + điểm dự phòng gắn cờ rõ chưa có weights 2A/2B) để demo thông luồng được ngay cả khi chưa train xong.
3. Đủ Tầng 0–3: 1 FPS <-> 12 FPS, Tamper Detection, Heartbeat 30s, Fast-Path 3 keyframes mờ mặt < 150 KB đẩy qua /ws/live <= 3.0s, worker nền nén MP4 6s hạ ưu tiên đa nền tảng (psutil BELOW_NORMAL_PRIORITY_CLASS trên Windows, os.nice(15) trên Linux/Jetson), và SQLite queue (runtime/events_queue.db, auto-purge 30 ngày).
4. Hoàn thiện 10 route: GET /health, WS /ws/live, POST /api/v1/stream/start, POST /api/v1/stream/stop, GET /api/v1/stream/mjpeg, GET /api/v1/stream/samples, GET /api/v1/events, GET /api/v1/events/{event_id}/keyframe/{idx}, GET /api/v1/events/{event_id}/clip, POST /api/v1/events/{event_id}/review.

Nghiệm thu bắt buộc: Chạy `pytest -v backend/tests/test_stream_events.py`, báo lệnh + exit code + kết quả thật.
```

---

## Prompt 6 — Backend Training Studio APIs (`EPIC-04b` — giao `helium high`, `neon high` duyệt)

```text
Đọc GEMINI.md, docs/API_CONTRACT.md và backend/app/main.py.
Phạm vi file duy nhất: backend/app/core/job_runner.py, backend/app/api/training.py, backend/tests/test_training_api.py (và chỉ thêm 1 dòng include_router trong backend/app/main.py).

Yêu cầu (viết 100% code đầy đủ, khớp 1:1 API_CONTRACT.md):
1. Dựng job_runner.py chạy subprocess không nghẽn (dùng sys.executable, tương thích Windows & Linux) cho các script trong training/scripts/, lưu tail log và parse epoch metrics.
2. Hoàn thiện đủ 6 route:
   - GET /api/v1/training/datasets (đúng 6 bộ CCTV: rwf2000, airtlab, surv_fight, rlvs_clean, unidatapro_cross_test, gmdcsa24_fall kèm trạng thái thật từ datasets/dataset_manifest.json)
   - POST /api/v1/training/datasets/pull
   - POST /api/v1/training/jobs
   - GET /api/v1/training/jobs/{job_id}
   - GET /api/v1/training/models (đọc checkpoints/onnx trên đĩa + số đo thật từ runtime/benchmark_results.json)
   - POST /api/v1/training/models/activate (đổi nóng model active cho worker)

Nghiệm thu bắt buộc: Chạy toàn bộ `pytest -v` trong backend pass 100%, báo lệnh + exit code, sau đó neon high cập nhật project_manifest.json và chạy sync_project_state.py --stamp.
```

---

## Prompt 7 — Frontend Khung Next.js & Màn hình Vận hành `/` + `/events` (`EPIC-05a` — giao `helium high`)

```text
Đọc GEMINI.md, docs/API_CONTRACT.md và frontend/README.md.
Phạm vi file duy nhất: frontend/ (ngoại trừ frontend/src/app/training/**).

Yêu cầu thiết kế & ràng buộc cấm (viết 100% code đầy đủ):
1. Khởi tạo Next.js App Router + TypeScript + Tailwind CSS với `output: 'export'` trong next.config.ts để build tĩnh ra frontend/out/. Tạo src/lib/types.ts khớp 1:1 snake_case với API_CONTRACT.md và src/lib/api.ts.
2. Phong cách Warm Editorial Cream (`#F5F1E9`/`#FDFCF9`) / Architectural Graphite (`#121211`/`#1A1A18`), Navigation Rail gọn 76–80px. CẤM gradient tím-xanh neon, CẤM phát sáng lòe loẹt, CẤM nút giả.
3. CẤM TUYỆT ĐỐI chữ kỹ thuật/hệ thống trên `/` và `/events`: KHÔNG hiện tên model AI, Tier 0–3, FPS, GPU/VRAM, đường dẫn /api/..., hay enum tiếng Anh (RED_CONFIRMED, YELLOW_REVIEW, PLAY_VETOED). Dùng 100% tiếng Việt tự nhiên cho giám thị.
4. Trang `/` (Giám sát 1 Camera): Khung MJPEG lớn, bộ chọn nguồn (Webcam / RTSP / Video mẫu từ GET /api/v1/stream/samples), công tắc bật-tắt mờ mặt, thanh trạng thái cảnh báo tiếng Việt, ngăn kéo sự kiện 3 ảnh + phát lại MP4, chỉ báo kết nối thiết bị gọn gàng (Đang giám sát / Mất tín hiệu).
5. Trang `/events`: Bảng lịch sử sự kiện, modal xem 3 ảnh chụp + clip MP4 mờ mặt và nút xác minh (Xác nhận bạo lực / Đùa giỡn / Báo nhầm).

Nghiệm thu bắt buộc: Chạy `cd frontend && npm run build`, báo lệnh + exit code, xác nhận frontend/out/ sinh sạch với 0 lỗi TS.
```

---

## Prompt 8 — Frontend Trang `/training` Gọn Sạch (`EPIC-05b` — giao `helium high`)

```text
Đọc GEMINI.md, docs/API_CONTRACT.md và frontend/README.md.
Phạm vi file duy nhất: frontend/src/app/training/**, frontend/src/components/training/** (và thêm link điều hướng nếu chưa có).

Yêu cầu thiết kế (viết 100% code đầy đủ):
1. Giữ đồng bộ phong cách Warm Editorial Cream / Architectural Graphite, sạch sẽ, không AI-slop.
2. Hiển thị ĐỦ thông số để kiểm tra nhưng NGẮN GỌN dạng bảng/chỉ số, KHÔNG viết nhiều chữ kỹ thuật hay đoạn mô tả hệ thống rườm rà:
   - Bảng 6 bộ CCTV (trạng thái, số clip, nút Tải).
   - Bảng điều khiển chạy huấn luyện (chọn bước, epoch/batch, nút Chạy/Dừng, thanh tiến độ và log rút gọn).
   - Bảng chỉ số kiểm định đọc thật từ runtime/benchmark_results.json (Loss, F1, Precision, Recall, FPR, Confusion Matrix) + danh sách model & nút Kích hoạt test nóng.
   - Thanh chỉ số thiết bị gọn (FPS, RAM, nhiệt độ, trạng thái kết nối).
3. Khi chưa có benchmark JSON thật, hiện trạng thái trống rõ ràng ("Chưa có số liệu đo"), TUYỆT ĐỐI không điền số giả.

Nghiệm thu bắt buộc: Chạy `cd frontend && npm run build` (0 lỗi TS), chạy thử `uvicorn backend.app.main:app` kiểm tra http://localhost:8000/ mở được đủ 3 trang /, /events, /training. Sau đó neon high cập nhật project_manifest.json và chạy sync_project_state.py --stamp.
```

---

## Prompt 9 — Kiểm toán E2E, Đóng gói Gọn Nhẹ & Triển khai Jetson Orin Nano 8GB (`EPIC-06` — `neon high`)

```text
Đọc GEMINI.md, docs/PROJECT_STATE.md và docs/MASTER_LAB_TASKS.md (EPIC-06).
Phạm vi file duy nhất: deploy/jetson/package_for_jetson.py, deploy/jetson/systemd/safecam.service, deploy/jetson/README.md, docs/project_manifest.json.

Yêu cầu (viết 100% code đầy đủ):
1. Kiểm toán E2E trên máy phát triển:
   - Chạy toàn bộ backend `pytest -v` và frontend `npm run build`.
   - Quét source `/` và `/events` xác nhận 0 rò rỉ chữ hệ thống/tên model/enum tiếng Anh/FPS/GPU/VRAM.
   - Chạy thử luồng demo thật qua FastAPI với 1 clip đánh thật và 1 clip đùa giỡn từ runtime/demo_clips/ kiểm tra /api/v1/stream/mjpeg, /ws/live, 3 keyframes mờ mặt < 150 KB và clip MP4 6s.
2. Viết deploy/jetson/package_for_jetson.py tạo gói runtime sạch (chỉ gồm backend/, configs/, deploy/jetson/, frontend/out/, models/onnx/ — loại bỏ hoàn toàn training/, datasets/, models/checkpoints/, frontend/node_modules/, .venv/) kèm SHA256SUMS.
3. Viết deploy/jetson/systemd/safecam.service và cập nhật deploy/jetson/README.md với lệnh chạy Gate 1 trên Jetson Orin Nano 8GB 25W (headless multi-user.target, SSD NVMe, `bash deploy/jetson/02_build_trt_engines.sh --benchmark-25w`, `tegrastats` kiểm RAM < 5.5 GB, SoC < 80°C, Fast-Path p95 <= 3.0s).

Nghiệm thu bắt buộc: Báo cáo trung thực đủ lệnh + exit code + kết quả từng bước (gắn nhãn ĐÃ ĐO THẬT cho phần chạy trên máy dev và CHƯA KIỂM CHỨNG TRÊN JETSON cho phần bo mạch thật), cập nhật project_manifest.json và chạy sync_project_state.py --stamp.
```
