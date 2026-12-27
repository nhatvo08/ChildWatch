# Frontend — ChildWatch Web App (Next.js Static Export)

Giao diện quản trị và giám sát 1 Camera cho **ChildWatch (Full Config A)**.
Ứng dụng dùng **Next.js App Router + TypeScript + Tailwind CSS** với cấu hình `output: 'export'` trong `next.config.ts` để build gói tĩnh vào `frontend/out/`, sau đó được **FastAPI phục vụ trực tiếp tại cổng `8000`** (không cài Node.js trên Jetson Orin Nano).

## 1. Quy Chuẩn Giao Diện Sạch (Human-First, Zero AI-Slop)

### Bảng màu & Bố cục
- **Light Mode — Warm Editorial Cream:** nền `#F5F1E9`, bề mặt thẻ `#FDFCF9`, đường viền trung tính ấm, độ tương phản chữ đạt WCAG AA.
- **Dark Mode — Architectural Graphite:** nền `#121211`, bề mặt thẻ `#1A1A18`, chữ sáng dễ đọc lâu dài cho phòng trực giám thị.
- **Navigation Rail:** gọn `76–80px` bên trái, chỉ gồm các lối điều hướng thật (`/`, `/events`, `/training`).
- **Cấm tuyệt đối:** gradient tím-xanh neon, hiệu ứng phát sáng lòe loẹt, icon trang trí thừa, dữ liệu giả (mock metrics), hoặc nút không gắn hành động thật.

### Ranh giới ngôn ngữ hiển thị (KHÔNG ĐƯỢC VI PHẠM)
- **Trang vận hành `/` (Giám sát trực tiếp) và `/events` (Lịch sử sự kiện):**
  - **0% chữ kỹ thuật / hệ thống:** cấm hiển thị tên model AI (`YOLO`, `DyadGCN`, `VideoMAE`, `YuNet`, `ONNX`, `TensorRT`), cấm `Tier 0–3`, cấm `FPS`, `GPU/VRAM`, đường dẫn `/api/...`, hoặc enum tiếng Anh thô (`RED_CONFIRMED`, `YELLOW_REVIEW`, `PLAY_VETOED`, `YELLOW_WATCH`).
  - Dùng **100% tiếng Việt tự nhiên** cho giáo viên/giám thị: *"Đang giám sát"*, *"Cần chú ý"*, *"Cần xác minh ngay"*, *"Xác nhận bạo lực"*, *"Đùa giỡn"*, *"Báo nhầm"*, *"Thiết bị ổn định"*, *"Mất tín hiệu"*.
- **Trang `/training` (Training Studio):**
  - Hiển thị **đủ thông số để kiểm tra** (6 bộ CCTV, tiến độ epoch, Loss, F1, Precision, Recall, FPR, Confusion Matrix đọc thật từ `runtime/benchmark_results.json`, kích hoạt model test nóng, và thanh chỉ số thiết bị FPS/RAM/nhiệt độ).
  - Trình bày ngắn gọn dạng bảng/chỉ số; khi chưa có file đo thật bắt buộc hiện trạng thái trống *"Chưa có số liệu đo"*.

## 2. Hợp Đồng Dữ Liệu & Bảo Mật Client-Side

- File `src/lib/types.ts` bắt buộc khớp 1:1 theo **`snake_case`** với `docs/API_CONTRACT.md`.
- Chỉ render nội dung động qua text binding an toàn của React; cấm `dangerouslySetInnerHTML`, cấm chèn URL không qua kiểm tra scheme (chỉ cho phép relative `/api/v1/...` hoặc `ws://`/`wss://` cùng origin).
- Chặn đầu vào không hợp lệ ở form chọn nguồn camera và nút xác minh sự kiện trước khi gọi API.

## 3. Lệnh Phát Triển & Build Tĩnh (Triển khai ở Prompt 7 & 8)

```powershell
cd frontend
npm install
npm run build
# Kiểm tra gói tĩnh sinh tại frontend/out/index.html và phục vụ qua FastAPI:
cd ..
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```
