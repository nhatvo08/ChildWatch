# GEMINI.md — Luật Tối Thượng Dự Án ChildWatch (SafeCam AI — Full Config A)

> Tài liệu này khóa cứng ranh giới kiến trúc, quy trình SSOT, kiểm thử trung thực và chuẩn giao diện cho mọi phiên làm việc của AI trên Monorepo `ChildWatch`.

## 1. Ranh Giới Kiến Trúc Khóa Cứng (Full Config A)

- **Thiết bị đích (Edge):** NVIDIA Jetson Orin Nano 8GB Super (`25W`, headless `multi-user.target`, SSD M.2 NVMe, Pin RTC + NTP `<= 100 ms`, UPS 1000VA). Bo mạch có `NVDEC`, **không có `NVENC`**. Không chạy OS/log trên microSD; chỉ vận hành kiến trúc **1 Camera chủ lực @ 12 FPS** (không pha trộn kiến trúc multi-server nhiều camera).
- **Pipeline AI 4 tầng (Tầng 0–3):**
  - **Tầng 0:** MediaMTX + NVDEC (`1 FPS` nghỉ ↔ `12 FPS` hoạt động), Tamper Detection `<= 60s`, Heartbeat `30s`.
  - **Tầng 1:** `YOLO26s-pose` (`672×384`, tỉ lệ 16:9 không letterbox) + theo dõi IoU + `DyadTube(min_id, max_id)` + `Homography / Torso-Scale` + Top-12 cặp theo `S_prio`.
  - **Tầng 2 (Dual-Stream bắt buộc):**
    - Nhánh 2A: `DyadGCN-Lite` (~1.49M params, cửa sổ 3.2s).
    - Nhánh 2B: `VideoMAE-v2-Small` (`ViT-Small`, ~21.88M params, `16×224×224`, `Semaphore=1`). Tuyệt đối không dùng biến thể `ViT-Base` (~86M params) vì gây OOM trên thiết bị 8GB RAM/VRAM; tuyệt đối không tắt nhánh 2B.
    - Hợp nhất: **Occlusion-Gated Fusion** + Temperature Scaling.
  - **Tầng 3:** `Co-Walking Veto` (hậu kiểm 1.5s, cosine similarity `>= 0.70`) + 3 mức cảnh báo vận hành (`NORMAL`, `YELLOW_REVIEW`, `RED_CONFIRMED`).
  - **Kênh kích hoạt:** Bật `kinetic_K`, `bullying_B`, `fall_rule_F`; tắt tuyệt đối `weapon_W` (`false`) và không thu âm mặc định (tuân thủ Luật 91/2025/QH15).
- **Quyền riêng tư & An toàn dữ liệu:**
  - **Double Face Blur tại biên:** `YuNet (MIT) ∪ Pose Head Box`, mục tiêu che mặt `>= 95%`, lỗi/không nạp được detector phải fallback fail-closed.
  - Xử lý nội bộ On-Premise, thông điệp cảnh báo trung lập **"Cần xác minh"**, tự động xóa dữ liệu sau **30 ngày** (Nghị định 13/2023/NĐ-CP).
  - Chỉ admin có cả quyền camera và clear_live, xác thực lại qua WSS nội bộ, được xem trực tiếp riêng tối đa 5 phút. Không lưu ảnh rõ. Không đẩy video/ảnh gốc chưa làm mờ ra ngoài; không commit weights, dataset hoặc video lên Git.
  - **Che mặt Option A (Admin điều khiển Live MJPEG):** Mọi bằng chứng lưu (3 keyframes, clip MP4, ảnh mẫu `sample_images`) và `GET /api/v1/camera/snapshot` luôn mờ 100% và sạch overlay. Riêng luồng Live MJPEG tuân theo công tắc `POST /api/v1/stream/privacy` (`anonymize_faces`, `show_overlay`) do `admin` có `camera_access` điều khiển toàn cục ở cả chế độ thường lẫn School Mode (mặc định bật che mặt, tắt overlay; chặn `403` với `operator`/`board` và ghi đầy đủ nhật ký `audit`).
- **Ghi hình & Hàng đợi:**
  - **Fast-Path `<= 3.0s`:** gửi ngay **3 keyframes mờ mặt `< 150 KB`** qua `/ws/live`.
  - **Async Worker:** nén clip MP4 đã che theo mốc bắt đầu (xô xát, dồn góc 8 giây trước + 7 giây sau, loại khác 6 giây) trên tiến trình nền hạ ưu tiên CPU (`os.nice(15)` trên Linux/Jetson, `psutil.BELOW_NORMAL_PRIORITY_CLASS` trên Windows) — tuyệt đối không chặn luồng inference chính.
  - Lưu hàng đợi ngoại tuyến SQLite `runtime/events_queue.db` chịu tải `>= 24h` + Auto-Purge 30 ngày.
- **Giao diện & Serving:**
  - Next.js App Router với `output: 'export'` sinh gói tĩnh `frontend/out/`, được FastAPI phục vụ trực tiếp tại cổng `8000`.
  - **KHÔNG cài Node.js trên Jetson** và loại bỏ hoàn toàn ứng dụng desktop Qt cũ.

## 2. Quy Trình SSOT & Tự Động Đồng Bộ

1. Trước khi sửa code, luôn đọc `docs/PROJECT_STATE.md` và `docs/API_CONTRACT.md`.
2. **KHÔNG sửa tay `docs/PROJECT_STATE.md`**. Nguồn chân lý duy nhất là `docs/project_manifest.json`.
3. Sau mỗi mốc hoàn thành, cập nhật `docs/project_manifest.json` và chạy:
   ```powershell
   python .agents/skills/project-sync-keeper/scripts/sync_project_state.py --stamp
   ```
4. Mọi thay đổi đều phải giữ exit code `0` cho cả `sync_project_state.py` (bao gồm kiểm tra từ cấm) và `session_brief.py`.

## 3. Zero-Fabrication & Honest Test Reporting

- Tuyệt đối không bịa số liệu, không đoán kết quả chạy thử, không điền dữ liệu mẫu giả vào báo cáo hoặc bảng benchmark.
- Chỉ được ghi `PASS` / `DONE` sau khi trực tiếp chạy lệnh kiểm thử và trình bày rõ: **lệnh đã chạy + exit code + kết quả/log đọc thật từ đĩa**.
- Mọi kết luận trạng thái bắt buộc gắn một trong ba nhãn:
  - `ĐÃ ĐO THẬT`
  - `MỚI CODE - CHƯA TEST`
  - `CHƯA KIỂM CHỨNG TRÊN JETSON`

## 4. Anti-Laziness & Chất Lượng Mã Nguồn

- Viết **100% code đầy đủ**, chạy được ngay; cấm cắt bớt, cấm để `TODO`, cấm `pass` rỗng, cấm chú thích kiểu `// ... code tương tự`.
- Tuân thủ kiểm tra đầu vào nghiêm ngặt (allowlist, chống Path Traversal, parameterized SQLite queries, không hardcode secret, xử lý ngoại lệ an toàn không rò rỉ stack trace nội bộ ra client).
- Tách sạch môi trường Train/Dev (`training/`, `datasets/`, `frontend/node_modules/`) với gói Runtime đẩy lên Jetson (`backend/`, `configs/`, `deploy/jetson/`, `frontend/out/`, `models/onnx/`).

## 5. Quy Chuẩn Giao Diện Sạch (Human-First, Zero AI-Slop)

- **Màn hình vận hành (`/` và `/events`):**
  - **0% chữ kỹ thuật / hệ thống:** cấm hiển thị tên model AI (`YOLO`, `DyadGCN`, `VideoMAE`, `YuNet`, `ONNX`, `TensorRT`), cấm `Tier 0–3`, cấm `FPS`, `GPU/VRAM`, đường dẫn `/api/...`, hoặc enum tiếng Anh thô (`RED_CONFIRMED`, `YELLOW_REVIEW`, `PLAY_VETOED`).
  - Dùng **100% tiếng Việt tự nhiên** dành cho giáo viên/giám thị (*"Đang giám sát"*, *"Cần chú ý"*, *"Cần xác minh ngay"*, *"Thiết bị ổn định"*, *"Mất tín hiệu"*).
- **Phong cách thị giác:**
  - Light mode: **Warm Editorial Cream** (`#F5F1E9` / `#FDFCF9`).
  - Dark mode: **Architectural Graphite** (`#121211` / `#1A1A18`).
  - Navigation Rail gọn `76–80px`.
  - Cấm gradient tím-xanh neon, hiệu ứng phát sáng lòe loẹt, icon trang trí thừa, số liệu giả hay nút không có chức năng thật.
- **Màn hình `/training` (Training Studio):**
  - Hiển thị **đủ thông số để kiểm tra** (6 bộ CCTV, số clip/split, tiến độ epoch, Loss, F1, Precision/Recall, FPR, Confusion Matrix từ `runtime/benchmark_results.json`, kích hoạt model test nóng, và chỉ số thiết bị FPS/RAM/nhiệt độ).
  - Trình bày **ngắn gọn dạng bảng/chỉ số**, không viết nhiều đoạn giải thích kỹ thuật dài dòng. Khi chưa có file đo thật thì hiển thị trạng thái trống rõ ràng (*"Chưa có số liệu đo"*).
