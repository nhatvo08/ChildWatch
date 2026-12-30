# API_CONTRACT.md — Hợp Đồng API Khóa Cứng (ChildWatch v2.0 — Full Config A)

> Tài liệu này là hợp đồng duy nhất giữa **Backend (`backend/app/core/models.py`)** và **Frontend (`frontend/src/lib/types.ts`)**.
> Mọi tên trường JSON bắt buộc tuân thủ **`snake_case` khớp 1:1** giữa Pydantic v2 và TypeScript.
> Các thao tác HTTP theo OpenAPI (gồm `/health`) và 2 WebSocket. 15 REST ban đầu và WebSocket giữ đường dẫn cũ. Phần mở rộng một camera bên dưới bổ sung phân quyền, xử lý sự cố và học có giám sát.

### Chẩn đoán TensorRT trên `GET /health`

Các trường bổ sung không thay đổi `pipeline_mode=dual_stream_onnx` hay tên mô hình trên giao diện.

- `session_providers` có bốn khóa `pose`, `dyad`, `video`, `yunet`. Khi chạy trực tiếp trên Jetson, mỗi giá trị là `["TensorRT"]`, `ort_providers` là danh sách trống. Máy phát triển có thể dùng ONNX Runtime hoặc OpenCV.
- `trt_execution` là đối tượng theo tên `pose_672x384`, `dyadgcn_lite`, `videomae_v2_small`, `yunet_mit`. Mỗi mục gồm `engine_sha256` (chuỗi hex 64 ký tự), `fp16_layers`, `successful_runs` và `errors` (số nguyên không âm). Đếm lớp tính toán có đầu vào và đầu ra FP16 qua Engine Inspector. Có thể có lớp dùng FP32. Chỉ tính lần suy luận hoàn thành với đầu ra hữu hạn sau khi chạy thử khởi động.
- `verified_trt_fp16` là danh sách tên có lớp FP16, đã xử lý dữ liệu và không có lỗi trong phiên dịch vụ hiện tại. Khi chạy ngoài bộ TensorRT trực tiếp, trả `trt_execution={}` và `verified_trt_fp16=[]`. Cờ `inference_pack_ready.trt` chỉ thể hiện sự hiện diện tệp. Nghiệm thu còn so mã băm với bộ đã kiểm tra trên máy.

### Mở rộng một camera EPIC-08

- EventPrivacy bổ sung clip_policy (legacy_6 mặc định cho dữ liệu cũ, violence_8_7 cho fight và bullying_corner mới), clip_before_sec, clip_after_sec, clip_start_utc, clip_end_utc (null khi chưa có), clip_gaps_sec (mảng cặp giây so với onset_utc). Cửa sổ [T−8,T+7) theo thời gian nguồn. Không chờ xong clip mới gửi phiếu.
- EventRecord thêm linked_ids (mặc định []) và zone (mặc định null, khi restricted_entry có id, name, count, unknown_entry, exited_utc). Chỉ phiếu này nhận confirmed_entry, không có verified_kind hay nhãn học. Báo cáo thêm zones gồm name,total,confirmed,false_positive,mean_ack_sec,linked.
- GET camera thêm geometry_meta (version, environment, actor, at, can_restore). Geometry thêm restricted gồm id, name, enabled, points theo tỉ lệ 0–1. POST geometry nhận thêm version, environment để phát hiện cấu hình cũ. POST camera/geometry/restore khôi phục bản trước cùng góc. version và environment bắt buộc khi sửa vùng cấm hoặc phục hồi. GET camera/snapshot luôn trả JPEG đã che mặt 100% và sạch overlay (tách biệt với Live MJPEG).
- User thêm clear_live mặc định false. Chỉ admin tài khoản cá nhân có camera_access và clear_live mở WSS /ws/private cùng nguồn cho webcam hoặc RTSP. Gửi một JSON {password,otp,reason}, nhận {expires_at} giây Unix rồi từng JPEG nhị phân tối đa 300 giây. Đóng khi rời tab, hết quyền, mất nguồn hoặc hết hạn. Không có API lưu hay tải hình rõ. Mọi bằng chứng lưu và `/api/v1/camera/snapshot` luôn được che mặt 100%.
- GET camera thêm pending[].thumbnail (đường dẫn ảnh đã che hoặc null), readiness (days, train và holdout có positive và negative, ready), previous_version. GET camera/normal/{sample}/thumbnail chỉ trả ảnh của mẫu đang chờ duyệt khi còn quyền học. POST camera/decision nhận expected_trial, expected_active để từ chối quyết định trên phiên bản đã đổi. Kết quả đo mới thêm correct (dương tính đúng), false_positive.

### Quyền và dữ liệu camera

Mọi API riêng tư trả 401 khi chưa xác thực, 403 khi thiếu quyền, 409 khi trạng thái xung đột và 422 khi đầu vào sai. Phiên cookie HttpOnly có hạn 8 giờ. Tài khoản quản trị cần mã TOTP. Không truyền khóa trên URL. Thay đổi hoặc khóa tài khoản hủy các phiên liên quan, gồm cả luồng đang xem. Chế độ thử không tài khoản chỉ dùng trên máy cục bộ. BGH đọc tổng hợp và sửa lịch. Quyền xem hình cấp riêng. Giám thị nhận và duyệt phiếu, quản trị viên khác người duyệt mới được sửa kết luận với lý do.

Chỉ quản trị có quyền camera mới dùng các đường dẫn sau dưới `/api/v1/camera`.

| Thao tác | Dữ liệu vào và đầu ra |
|---|---|
| GET | Trả geometry, policy, active, trial, compare, field, profile, pending, rows, excluded, withdrawn, purge, decision, quiet, training_available, shifted. Chưa có bản học thì active và trial là null. |
| POST /geometry | polygons là danh sách đa giác lồi, points là bốn góc theo chiều kim đồng hồ từ trái trên hoặc mảng rỗng. Tọa độ trên ảnh 672×384, width_m và depth_m tính theo mét. Dừng luồng để lưu. Trả hình học đang áp dụng. |
| POST /policy | consent, reference, minimum, move. Trả môi trường hiện hành và chính sách. Chuyển góc khi đã dừng luồng. Thu hồi quyền xóa các mẫu bổ sung. |
| POST /normal/{sample}?accept=true | Xác nhận hoặc loại một mẫu thống kê chờ duyệt. Trả ok. |
| POST /decision | action nhận train, approve, reject, rollback, reset, quiet, live hoặc attest. Bắt buộc reason, kèm day khi xác nhận ngày học. Trả action, actor, at, reason, version. Bộ hỗ trợ chỉ xếp ưu tiên ca vàng. |

`ntp_offset_ms` nhận null khi không đo được. `sent_utc` là thời điểm tạo phiếu, mốc bàn giao thực tế nằm trong history. `privacy.clip_reason` và `learning_hint` có thể null. `environment` nhận diện góc nhìn. `related_by` là người báo có liên quan. `report=true` loại demo và sự cố kỹ thuật. Báo cáo có thêm waiting_delivery, last_attempt_utc, mỗi ngày thêm waiting_ack và observed_sec. Chi tiết thử nghiệm trong backend/tests/test_operations.py, test_temporal.py, test_adaptation.py và test_release.py.

### Mở rộng vận hành một camera

Tiền tố `/api/v1`. Các thao tác trả JSON. Ngày theo giờ Việt Nam, thời điểm truyền ISO 8601 có múi giờ.

- GET /auth/me và POST /auth/login {username,password,otp?} trả {user,mode,capabilities,lan_route}. POST /auth/logout thu hồi cookie. Mode demo chỉ dùng nội bộ, token tương thích hoặc accounts. GET và POST /auth/users quản trị {username,role: admin|operator|board,enabled,camera_access,mfa}, khi ghi nhận thêm password và totp_secret nếu thay đổi. GET /audit?limit=50 trả {valid,entries:[{actor,action,target,result,at_utc}]}.
- GET /auth/operators trả tên người trực. GET và POST /duty quản lý {id,starts_at,ends_at,primary,backup}. GET /duty/channels trả {desk,channels} ánh xạ kênh thông báo theo từng người trực. DELETE /duty/{id}. GET /reports?days=7 trả {days,rows,shadow_days,shadow_mode,model_version}. Mỗi ngày gồm day,total,red,yellow,confirmed_violence,playful,false_positive,pending,missed,overdue,acked_in_time,ack_due,limited,offline_sec.
- GET /events/page lọc level,state (open,closed,overdue hoặc ReviewState),kind,start,end,origin,offset,limit. Trả {items,total,open_count,closed_count,summary}. GET /events/alerts trả danh sách phiếu khẩn/sự cố camera đang mở (`pending`) để đồng bộ lại khi nối lại WebSocket. GET /events/{id}, GET /events/{id}/history [{actor,at_utc,action,detail}]. POST /events/missed {onset_utc,event_kind,note}. POST review nhận thêm verified_kind, related và trạng thái uncertain. Đã nhận hoặc chưa chắc vẫn là ca mở, trừ khi tiếp nhận lỗi camera.
- EventRecord thêm shadow_mode, is_demo, origin (manual hoặc camera), review thêm ack_by,ack_at_utc,reviewed_by,reviewed_at_utc,verified_kind (có thể null), overdue,escalated. Clip có thêm partial và clip_duration_sec. Telemetry thêm shadow_mode, last_frame_utc, anonymize_faces, target_fps, frame_latency_ms, scene_state, faces_blurred_count, motion_level, top_fusion_score, behavior_probs (xác suất 4 mức violence/possible/playful/normal kèm yellow_threshold & red_threshold), source_position_sec, source_duration_sec, frame_fit_mode và show_overlay. Bằng chứng lưu (3 ảnh khóa, clip MP4, `sample_images`) và `GET /api/v1/camera/snapshot` luôn được che mặt 100% và sạch overlay kể cả khi gửi `anonymize_faces=false`; riêng quản trị viên (`admin`) có `camera_access` có thể bật/tắt che mặt xem trực tiếp (`anonymize_faces`) và khung nhận diện trực quan (`show_overlay`) toàn cục trên luồng Live MJPEG qua `POST /api/v1/stream/privacy` (`{ "anonymize_faces"?: bool, "show_overlay"?: bool }`) ở cả chế độ thường lẫn School Mode (`CHILDWATCH_SCHOOL_MODE=1`, mặc định bật che mặt, tắt overlay; chặn 403 đối với `operator`/`board` và ghi đầy đủ nhật ký `audit`).
- Các đường dẫn bổ sung trước đây gồm POST /stream/upload, POST /stream/privacy, GET /events/summary, GET /training/jobs, POST /training/jobs/{job_id}/stop, GET /notifications/status và POST /notifications/test.

---

## 1. Core Enums (Khóa Cứng)

- **`AlertLevel`**: `"NORMAL" | "YELLOW_WATCH" | "YELLOW_REVIEW" | "RED_CONFIRMED" | "PLAY_VETOED"`
- **`EventKind`**: `"fight" | "bullying_corner" | "fall" | "tamper" | "restricted_entry"`
- **`StreamSourceType`**: `"rtsp" | "webcam" | "video_file"`
- **`ReviewState`**: `"pending" | "confirmed_entry" | "confirmed_violence" | "playful" | "false_positive" | "acknowledged" | "uncertain"`
- **`ClipState`**: `"building_async" | "ready" | "partial" | "failed" | "purged"`
- **`TrainingJobType`**: `"download_dataset" | "extract_pose" | "train_2a_dyadgcn" | "train_2b_videomae_small" | "train_fusion" | "export_onnx"`
- **`JobStatus`**: `"queued" | "running" | "completed" | "failed" | "stopped"`
- **`ComputeDevice`**: `"auto" | "cuda" | "cpu"`
- **`SceneState`**: `"idle" | "hibernate" | "monitoring" | "watching_pairs" | "verifying_behavior" | "alerting" | "signal_warning"`
- **`FrameFitMode`**: `"native_16_9" | "letterbox" | "cropped_16_9"`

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
  "target_fps": 12.0,
  "frame_latency_ms": 28.4,
  "tier_active": "TIER_2_DUAL_STREAM",
  "alert_level": "YELLOW_WATCH",
  "scene_state": "verifying_behavior",
  "people_count": 3,
  "active_pairs": 1,
  "faces_blurred_count": 3,
  "motion_level": 0.34,
  "top_fusion_score": 0.61,
  "behavior_probs": {
    "violence": 0.19,
    "possible": 0.56,
    "playful": 0.18,
    "normal": 0.07,
    "yellow_threshold": 0.52,
    "red_threshold": 0.86,
    "dominant": "possible"
  },
  "source_position_sec": null,
  "source_duration_sec": null,
  "frame_fit_mode": "native_16_9",
  "tamper_ok": true,
  "anonymize_faces": true,
  "show_overlay": false,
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

## 4. Nhóm 15 REST ban đầu và 1 WebSocket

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
| 8 | `GET /api/v1/events/{event_id}/clip` | Trả clip MP4 6 hoặc 15 giây mờ mặt khi `protected_media` đúng và `clip_state` là `ready` hoặc `partial` (thiếu đoạn). | Path: `event_id` | `video/mp4` binary (`409 Conflict` hoặc `404` nếu đang nén/chưa sẵn sàng). |
| 9 | `POST /api/v1/events/{event_id}/review` | Giáo viên/giám thị xác minh sự kiện để phục vụ audit & gắn nhãn huấn luyện. | `{ "review_state": "confirmed_violence" \| "confirmed_entry" \| "playful" \| "false_positive" \| "acknowledged" \| "uncertain", "verified_kind": "fight" \| "bullying_corner" \| "fall" \| null, "related": bool, "note": string }` | `EventRecord` đã cập nhật `review.review_state` và `review.training_label`. |

### Nhóm D — Training Studio & Quản lý Model (6 REST routes)

| # | Method & Path | Mô tả | Request / Query | Response chính |
| :---: | :--- | :--- | :--- | :--- |
| 10 | `GET /api/v1/training/datasets` | Trạng thái 6 bộ CCTV sạch (`rwf2000`, `airtlab`, `surv_fight`, `rlvs_clean`, `unidatapro_cross_test`, `gmdcsa24_fall`) đọc thật từ `datasets/dataset_manifest.json`. | Không | `{ "datasets": [{ "id": string, "name": string, "source": string, "role": string, "status": string, "clip_count": int, "splits": { "train": int, "val": int, "locked_test": int, "cross_test": int, "fall_calib": int } }], "manifest_present": boolean, "locked_test_sha256": string \| null, "audit_status": "verified" \| "overlap" \| "unknown" }` |
| 11 | `POST /api/v1/training/datasets/pull` | Kích hoạt job nền tải tập dữ liệu chọn lọc. | `{ "dataset_ids": string[], "limit_per_class": number \| null }` | `{ "job_id": string, "job_type": "download_dataset", "status": JobStatus }` |
| 12 | `POST /api/v1/training/jobs` | Tạo job chạy script huấn luyện/export tương ứng. | `{ "job_type": TrainingJobType, "epochs": int, "batch_size": int, "lr": float, "device": ComputeDevice }` | `{ "job_id": string, "job_type": TrainingJobType, "status": JobStatus, "created_at_utc": string }` |
| 13 | `GET /api/v1/training/jobs/{job_id}` | Theo dõi trạng thái job, log rút gọn (`tail_logs`), chỉ số theo epoch và đường dẫn checkpoint. | Path: `job_id` | `{ "job_id": string, "job_type": TrainingJobType, "status": JobStatus, "progress": float, "epoch_metrics": [...], "tail_logs": string[], "checkpoint_path": string \| null, "exit_code": int \| null }` |
| 14 | `GET /api/v1/training/models` | Liệt kê checkpoint/ONNX cục bộ kèm số liệu đo thật từ `runtime/benchmark_results.json` (không bịa số khi chưa có file). | Không | `{ "active_model_id": string \| null, "benchmark_available": bool, "models": [...], "benchmark": object \| null }` |
| 15 | `POST /api/v1/training/models/activate` | Chỉ nạp khi đã dừng nguồn. Chấp nhận `dual_stream_onnx`, `motion_fallback`, `pose_fallback`. Đổi lỗi trả 409. | `{ "model_id": string }` | `{ "active_model_id": string, "reloaded": bool, "message": string }` |

---

## 5. Ràng Buộc Bảo Mật & Kiểm Định Dữ Liệu API

1. **Chống Path Traversal:** Mọi tham số `event_id`, `job_id`, `model_id`, `source_uri` (khi `source_type == "video_file"`) phải được kiểm tra theo allowlist ký tự và kiểm tra `Path.resolve().is_relative_to(...)` trước khi đọc file.
2. **Bảo mật truy vấn SQLite:** 100% truy vấn dùng parameterized statements (`?`), không nối chuỗi SQL.
3. **Không rò rỉ thông tin nội bộ:** Lỗi 5xx trả JSON chuẩn hóa ngắn gọn, tuyệt đối không trả stack trace hoặc đường dẫn hệ thống nhạy cảm ra client.
4. **Quyền riêng tư mặc định:** Mọi keyframe và clip trả qua `/api/v1/events/*` bắt buộc đã qua **Double Face Blur** (`YuNet MIT ∪ Pose Head Box`); chỉ trả lỗi fail-closed nếu kiểm tra mờ mặt thất bại.
5. **Tách biệt giao diện:** Frontend tại `/` và `/events` chỉ hiển thị nhãn tiếng Việt tự nhiên cho giám thị (không in nguyên chuỗi enum `RED_CONFIRMED`, `YELLOW_REVIEW`, `PLAY_VETOED` hay tên model/đường dẫn `/api/...`).
