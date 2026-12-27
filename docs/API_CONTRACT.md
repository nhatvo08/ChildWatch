# API_CONTRACT.md — Hợp Đồng API Khóa Cứng (ChildWatch v2.0 — Full Config A)

> Tài liệu này là hợp đồng duy nhất giữa **Backend (`backend/app/core/models.py`)** và **Frontend (`frontend/src/lib/types.ts`)**.
> Mọi tên trường JSON bắt buộc tuân thủ **`snake_case` khớp 1:1** giữa Pydantic v2 và TypeScript.
> Tổng cộng: **15 REST endpoints + 1 WebSocket (`WS /ws/live`)**.

---

## 1. Core Enums (Khóa Cứng)

- **`AlertLevel`**: `"NORMAL" | "YELLOW_WATCH" | "YELLOW_REVIEW" | "RED_CONFIRMED" | "PLAY_VETOED"`
- **`EventKind`**: `"fight" | "bullying_corner" | "fall" | "tamper"`
- **`StreamSourceType`**: `"rtsp" | "webcam" | "video_file"`
- **`ReviewState`**: `"pending" | "confirmed_violence" | "playful" | "false_positive" | "acknowledged"`
- **`ClipState`**: `"building_async" | "ready" | "failed" | "purged"`
- **`TrainingJobType`**: `"download_dataset" | "extract_pose" | "train_2a_dyadgcn" | "train_2b_videomae_small" | "train_fusion" | "export_onnx"`
- **`JobStatus`**: `"queued" | "running" | "completed" | "failed" | "stopped"`
- **`ComputeDevice`**: `"auto" | "cuda" | "cpu"`

---

## 2. Schema 1 — `event.created` (v2.0)

```json
{
  "schema_version": "2.0",
  "type": "event.created",
  "event_id": "EVT-20261226-CAM1-0001",
  "device_id": "orin-nano-demo-01",
  "camera_id": "CAM-01",
  "zone_type": "staircase_torso_scale",
  "level": "RED_CONFIRMED",
  "event_kind": "fight",
  "message": "Cần giáo viên xác minh tại Khu vực Camera 01",
  "scores": {
    "dyad_gcn": 0.86,
    "videomae_small": 0.89,
    "fusion_score": 0.88,
    "co_walking_veto": false
  },
  "timestamps": {
    "onset_utc": "2026-12-26T07:15:10.120Z",
    "sent_utc": "2026-12-26T07:15:12.680Z",
    "ntp_offset_ms": 18
  },
  "review": {
    "ack_deadline_sec": 60,
    "review_due_hours": 24,
    "review_state": "pending",
    "training_label": null
  },
  "privacy": {
    "face_blur_method": "YUNET_MIT_UNION_POSE_HEAD",
    "face_blurred_ratio": 0.98,
    "keyframes": [
      "/api/v1/events/EVT-20261226-CAM1-0001/keyframe/0",
      "/api/v1/events/EVT-20261226-CAM1-0001/keyframe/1",
      "/api/v1/events/EVT-20261226-CAM1-0001/keyframe/2"
    ],
    "clip_state": "building_async",
    "clip_url": null,
    "auto_purge_days": 30
  },
  "model_version": "safecam-a-1.0.0"
}
```

---

## 3. Schema 2 — `WS /ws/live` Telemetry Frame

```json
{
  "timestamp_utc": "2026-12-26T07:15:12.500Z",
  "stream_running": true,
  "source_type": "rtsp",
  "fps_actual": 12.0,
  "tier_active": "TIER_2_DUAL_STREAM",
  "alert_level": "YELLOW_WATCH",
  "people_count": 3,
  "active_pairs": 1,
  "tamper_ok": true,
  "device_health": {
    "device": "Jetson Orin Nano 8GB / GPU Dev",
    "ram_used_mb": 3420,
    "ram_total_mb": 8192,
    "gpu_temp_c": 54.0,
    "uptime_sec": 1240
  },
  "latest_event": null
}
```

---

## 4. Danh Sách Đầy Đủ 15 REST Endpoints + 1 WebSocket

### Nhóm A — Sức khỏe hệ thống & Telemetry Realtime

| # | Method & Path | Mô tả | Request / Query | Response chính |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `GET /health` | Tình trạng server, cấu hình Config A, ONNX/TRT adapters đã nạp và trạng thái mount `frontend/out/`. | Không | `{ "status": "ok", "device_id": string, "camera_id": string, "config_loaded": bool, "models": {...}, "frontend_out_mounted": bool, "uptime_sec": int }` |
| WS | `WS /ws/live` | Stream telemetry realtime 1 camera + sự kiện Fast-Path (`event.created`). | Kết nối WebSocket | Đẩy định kỳ **Schema 2** (`WS /ws/live` Telemetry Frame) kèm `latest_event` khi có sự kiện mới. |

### Nhóm B — Điều khiển luồng Camera & Demo Samples (4 REST routes)

| # | Method & Path | Mô tả | Request Body | Response chính |
| :---: | :--- | :--- | :--- | :--- |
| 2 | `POST /api/v1/stream/start` | Khởi động worker 1 camera (hoặc chuyển nguồn). | `{ "source_type": StreamSourceType, "source_uri": string, "anonymize_faces": bool, "fall_channel_enabled": bool }` | `{ "stream_running": true, "source_type": StreamSourceType, "source_uri": string, "mode": string }` |
| 3 | `POST /api/v1/stream/stop` | Dừng camera worker, giải phóng `VideoCapture` và VRAM. | Không | `{ "stream_running": false, "stopped_at_utc": string }` |
| 4 | `GET /api/v1/stream/mjpeg` | Luồng video MJPEG trực tiếp đã làm mờ mặt theo cấu hình. | Không | `multipart/x-mixed-replace; boundary=frame` (JPEG frames). |
| 5 | `GET /api/v1/stream/samples` | Liệt kê clip demo cục bộ trong `runtime/demo_clips/` và tập test để UI chọn nhanh. | Không | `{ "samples": [{ "id": string, "name": string, "category": string, "path": string, "size_bytes": int }] }` |

### Nhóm C — Sự kiện, Chứng cứ mờ mặt & Xác minh giáo viên (4 REST routes)

| # | Method & Path | Mô tả | Request / Query | Response chính |
| :---: | :--- | :--- | :--- | :--- |
| 6 | `GET /api/v1/events` | Danh sách sự kiện từ SQLite queue (`runtime/events_queue.db`). | `?level=&limit=50` (`limit` trong `[1, 200]`) | `EventRecord[]` (mảng **Schema 1** sắp xếp mới nhất trước). |
| 7 | `GET /api/v1/events/{event_id}/keyframe/{idx}` | Trả ảnh JPEG mờ mặt (`idx` chỉ nhận `0`, `1`, `2`; dung lượng `< 150 KB`). | Path: `event_id`, `idx` (`0..2`) | `image/jpeg` binary (`Cache-Control: no-store`). |
| 8 | `GET /api/v1/events/{event_id}/clip` | Trả clip MP4 6s mờ mặt khi `clip_state == "ready"`. | Path: `event_id` | `video/mp4` binary (`409 Conflict` hoặc `404` nếu đang nén/chưa sẵn sàng). |
| 9 | `POST /api/v1/events/{event_id}/review` | Giáo viên/giám thị xác minh sự kiện để phục vụ audit & gắn nhãn huấn luyện. | `{ "review_state": "confirmed_violence" \| "playful" \| "false_positive" \| "acknowledged", "note": string }` | `EventRecord` đã cập nhật `review.review_state` và `review.training_label`. |

### Nhóm D — Training Studio & Quản lý Model (6 REST routes)

| # | Method & Path | Mô tả | Request / Query | Response chính |
| :---: | :--- | :--- | :--- | :--- |
| 10 | `GET /api/v1/training/datasets` | Trạng thái 6 bộ CCTV sạch (`rwf2000`, `airtlab`, `surv_fight`, `rlvs_clean`, `unidatapro_cross_test`, `gmdcsa24_fall`) đọc thật từ `datasets/dataset_manifest.json`. | Không | `{ "datasets": [{ "id": string, "name": string, "source": string, "role": string, "status": string, "clip_count": int, "splits": { "train": int, "val": int, "locked_test": int, "cross_test": int } }] }` |
| 11 | `POST /api/v1/training/datasets/pull` | Kích hoạt job nền tải tập dữ liệu chọn lọc. | `{ "dataset_ids": string[], "limit_per_class": number \| null }` | `{ "job_id": string, "job_type": "download_dataset", "status": JobStatus }` |
| 12 | `POST /api/v1/training/jobs` | Tạo job chạy script huấn luyện/export tương ứng. | `{ "job_type": TrainingJobType, "epochs": int, "batch_size": int, "lr": float, "device": ComputeDevice }` | `{ "job_id": string, "job_type": TrainingJobType, "status": JobStatus, "created_at_utc": string }` |
| 13 | `GET /api/v1/training/jobs/{job_id}` | Theo dõi trạng thái job, log rút gọn (`tail_logs`), chỉ số theo epoch và đường dẫn checkpoint. | Path: `job_id` | `{ "job_id": string, "job_type": TrainingJobType, "status": JobStatus, "progress": float, "epoch_metrics": [...], "tail_logs": string[], "checkpoint_path": string \| null, "exit_code": int \| null }` |
| 14 | `GET /api/v1/training/models` | Liệt kê checkpoint/ONNX cục bộ kèm số liệu đo thật từ `runtime/benchmark_results.json` (không bịa số khi chưa có file). | Không | `{ "active_model_id": string \| null, "benchmark_available": bool, "models": [...], "benchmark": object \| null }` |
| 15 | `POST /api/v1/training/models/activate` | Đổi nóng model đang nạp trong worker demo. | `{ "model_id": string }` | `{ "active_model_id": string, "reloaded": bool, "message": string }` |

---

## 5. Ràng Buộc Bảo Mật & Kiểm Định Dữ Liệu API

1. **Chống Path Traversal:** Mọi tham số `event_id`, `job_id`, `model_id`, `source_uri` (khi `source_type == "video_file"`) phải được kiểm tra theo allowlist ký tự và kiểm tra `Path.resolve().is_relative_to(...)` trước khi đọc file.
2. **Bảo mật truy vấn SQLite:** 100% truy vấn dùng parameterized statements (`?`), không nối chuỗi SQL.
3. **Không rò rỉ thông tin nội bộ:** Lỗi 5xx trả JSON chuẩn hóa ngắn gọn, tuyệt đối không trả stack trace hoặc đường dẫn hệ thống nhạy cảm ra client.
4. **Quyền riêng tư mặc định:** Mọi keyframe và clip trả qua `/api/v1/events/*` bắt buộc đã qua **Double Face Blur** (`YuNet MIT ∪ Pose Head Box`); chỉ trả lỗi fail-closed nếu kiểm tra mờ mặt thất bại.
5. **Tách biệt giao diện:** Frontend tại `/` và `/events` chỉ hiển thị nhãn tiếng Việt tự nhiên cho giám thị (không in nguyên chuỗi enum `RED_CONFIRMED`, `YELLOW_REVIEW`, `PLAY_VETOED` hay tên model/đường dẫn `/api/...`).
