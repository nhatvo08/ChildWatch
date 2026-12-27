# Triển Khai Jetson Orin Nano 8GB Super (25W) + Camera IP + Thông Báo Về Điện Thoại & Máy Tính

> **Trạng thái hiện tại:** `CHƯA KIỂM CHỨNG TRÊN JETSON` — toàn bộ mã nguồn runtime, bộ đóng gói, script cài đặt, tự kết nối lại RTSP, PWA cài trên điện thoại/PC và 3 kênh đẩy cảnh báo đã được kiểm thử trên máy phát triển, sẵn sàng triển khai trên bo mạch Jetson Orin Nano 8GB Super 25W.

---

## 1. Kiến Trúc Kết Nối Thực Tế (Jetson ↔ Camera ↔ Máy Tính / Điện Thoại)

```text
[Camera IP RTSP / PoE]
        │ (RTSP TCP H.264/H.265)
        ▼
[Jetson Orin Nano 8GB Super 25W — NVMe SSD, Headless]
  ├── mediamtx.service      (Proxy nội bộ rtsp://127.0.0.1:8554/cam1)
  └── safecam.service       (FastAPI :8000 + Dual-Stream ONNX/TRT + Double Face Blur)
        │
        ├── 1) Web App / PWA (:8000) ──► Máy tính phòng giám thị & Điện thoại (Wi-Fi LAN / Tailscale)
        │      • Xem trực tiếp mờ mặt + Chuông báo + Thông báo trình duyệt
        │      • Cài lên màn hình chính điện thoại/PC như App độc lập (manifest.webmanifest)
        │
        ├── 2) ntfy Push (On-Premise LAN hoặc Cloud) ──► App ntfy trên Android / iOS / PC (khóa màn hình vẫn nổ chuông)
        ├── 3) Telegram Bot ───────────────────────────► Điện thoại / PC (kèm ảnh mờ mặt < 150 KB trong < 2s)
        └── 4) Webhook JSON (HMAC-SHA256) ─────────────► App trường học riêng (FCM/APNs, Zalo OA relay, Home Assistant)
```

---

## 2. Yêu Cầu Phần Cứng & Hệ Điều Hành Trên Jetson (Config A)

- **Thiết bị:** NVIDIA Jetson Orin Nano 8GB Super ở chế độ **25W** (`sudo nvpmodel -m 2` + `sudo jetson_clocks`).
- **Lưu trữ:** Boot OS, `/opt/childwatch-runtime`, SQLite và log hoàn toàn trên **SSD M.2 NVMe** (không chạy trên microSD).
- **Chế độ hệ thống:** Headless (`sudo systemctl set-default multi-user.target`) để giữ RAM khả dụng `< 5.5 GB / 8 GB`.
- **Thời gian & Nguồn:** Pin RTC + `chrony` NTP (`chronyc tracking`, sai lệch `<= 100 ms`), **UPS 1000VA** chống tắt đột ngột.
- **Lưu ý codec:** Orin Nano có `NVDEC` (giải mã phần cứng RTSP) nhưng **không có `NVENC`** → hệ thống tự dùng `ffmpeg` CPU nền ưu tiên thấp (`os.nice(15)`) nén clip MP4 6s không chặn AI.
- **KHÔNG cài Node.js và KHÔNG cần PyTorch/Ultralytics trên Jetson:**
  - Giao diện Web/PWA đã được xuất tĩnh vào `frontend/out/` và do FastAPI phục vụ trực tiếp ở cổng `8000`.
  - Cả 4 model (`pose_672x384.onnx`, `dyadgcn_lite.onnx`, `videomae_v2_small.onnx`, `yunet_mit.onnx`) chạy trực tiếp qua **ONNXRuntime GPU / TensorRT + OpenCV**.

---

## 3. Đóng Gói Từ Máy Phát Triển & Cài Đặt Lên Jetson

### Bước 1 — Đóng gói sạch trên máy phát triển
```powershell
python deploy/jetson/package_for_jetson.py
# Tạo:
#   runtime/jetson_bundle/childwatch_jetson_runtime.tar.gz
#   runtime/jetson_bundle/SHA256SUMS
```

### Bước 2 — Chuyển gói sang Jetson & chạy trình cài đặt tự động
```bash
scp runtime/jetson_bundle/childwatch_jetson_runtime.tar.gz runtime/jetson_bundle/SHA256SUMS user@<jetson-ip>:/tmp/

# Trên Jetson:
cd /tmp && sha256sum -c SHA256SUMS
sudo mkdir -p /opt/childwatch-runtime
sudo tar -xzf childwatch_jetson_runtime.tar.gz --strip-components=1 -C /opt/childwatch-runtime
cd /opt/childwatch-runtime
sudo bash deploy/jetson/install_jetson.sh
```

> **Tăng tốc GPU trên JetPack 6:** Cài bánh xe `onnxruntime-gpu` tương ứng bản JetPack 6 của NVIDIA vào `/opt/childwatch-runtime/.venv` (xem Jetson AI Lab / NVIDIA PyPI index cho `aarch64`), sau đó khởi động lại `safecam.service`.

---

## 4. Kết Nối Camera IP Thực Tế (RTSP)

1. Đặt IP tĩnh cho Camera IP trên router trường học (ví dụ `192.168.1.50`), bật luồng phụ/chính H.264 độ phân giải `1280×720` @ `12–15 FPS` để nhẹ băng thông và tối ưu cho `672×384`.
2. Mở tệp cấu hình bí mật trên Jetson (quyền `640`, không bao giờ đẩy lên Git):
   ```bash
   sudo nano /etc/childwatch/childwatch.env
   ```
3. Điền địa chỉ RTSP của camera vào `SAFECAM_CAMERA_RTSP`:
   - Hikvision: `rtsp://admin:<mat_khau>@192.168.1.50:554/Streaming/Channels/101`
   - Dahua / Imou: `rtsp://admin:<mat_khau>@192.168.1.50:554/cam/realmonitor?channel=1&subtype=0`
   - TP-Link Tapo: `rtsp://<user>:<mat_khau>@192.168.1.50:554/stream1`
4. Khởi chạy dịch vụ (tự bật giám sát khi Jetson khởi động & tự kết nối lại nếu camera mất điện/rớt mạng):
   ```bash
   sudo systemctl restart mediamtx.service safecam.service
   sudo systemctl status mediamtx.service safecam.service
   ```

---

## 5. Cấu Hình Đẩy Thông Báo Về Máy Tính & Điện Thoại

Hệ thống đã tích hợp sẵn **4 lớp thông báo** (chỉ gửi ảnh đã làm mờ khuôn mặt `< 150 KB` và thông điệp trung lập *"Cần xác minh"*, tuân thủ Nghị định 13/2023 & Luật 91/2025):

### Cách 1 — Cài trực tiếp App trên Điện thoại & Máy tính (PWA nội bộ, không cần App Store)
- Trên máy tính phòng giám thị hoặc điện thoại cùng mạng Wi-Fi trường, mở `http://<jetson-ip>:8000/`.
- **Trên Chrome / Edge (PC & Android):** bấm biểu tượng **"Cài đặt ứng dụng" / "Thêm vào màn hình chính"**.
- **Trên iPhone (Safari):** bấm nút **Chia sẻ (Share) → Thêm vào MH chính**.
- Bấm nút **"Bật chuông báo"** ở góc trên màn hình Giám sát để phát chuông và bật thông báo khi có tình huống cần xác minh.

### Cách 2 — Đẩy thông báo kể cả khi tắt màn hình điện thoại qua **Telegram Bot** (nhanh nhất, < 2 giây, kèm ảnh mờ mặt)
1. Tạo bot bằng `@BotFather` trên Telegram để lấy `BOT_TOKEN` và tạo nhóm giáo viên lấy `CHAT_ID`.
2. Điền vào `/etc/childwatch/childwatch.env`:
   ```env
   CHILDWATCH_PUBLIC_URL=http://<jetson-ip>:8000
   CHILDWATCH_TELEGRAM_BOT_TOKEN=123456:ABC...
   CHILDWATCH_TELEGRAM_CHAT_ID=-1001234567890
   ```
3. Khởi động lại `safecam.service` và bấm kiểm tra:
   ```bash
   curl -X POST http://127.0.0.1:8000/api/v1/notifications/test
   ```

### Cách 3 — Đẩy thông báo **100% On-Premise trên mạng LAN** bằng **ntfy** (không ra Internet)
- Cài `ntfy` ngay trên Jetson (cổng `8090`) và cài app **ntfy** trên điện thoại Android/iOS của giáo viên, đăng ký topic nội bộ.
- Điền vào `/etc/childwatch/childwatch.env`:
  ```env
  CHILDWATCH_NTFY_URL=http://127.0.0.1:8090/childwatch-cam01
  ```

### Cách 4 — Kết nối App di động riêng của trường / Zalo OA / Home Assistant qua **Webhook JSON**
- Điền `CHILDWATCH_WEBHOOK_URL` và `CHILDWATCH_WEBHOOK_SECRET` trong `/etc/childwatch/childwatch.env`.
- Mỗi cảnh báo gửi JSON kèm chữ ký xác thực `X-ChildWatch-Signature: sha256=...` để máy chủ app di động (FCM/APNs) xác minh và bắn Push Notification.

---

## 6. Truy Cập Từ Xa An Toàn (Không Mở Port 8000 Ra Internet!)

Tuyệt đối **không mở Port Forwarding cổng 8000 trực tiếp ra Internet**. Nếu giáo viên/ban giám hiệu cần xem từ điện thoại 4G bên ngoài trường:
1. Cài **Tailscale** (hoặc **WireGuard VPN**) trên Jetson và trên điện thoại/máy tính được cấp quyền.
2. Bật `Tailscale Serve` (`HTTPS` tự động) để trình duyệt di động hỗ trợ đầy đủ Web Notification và cài PWA mượt mà.
3. Đặt thêm `CHILDWATCH_AUTH_TOKEN` (chuỗi ngẫu nhiên >= 32 ký tự) trong `/etc/childwatch/childwatch.env` nếu muốn yêu cầu mã xác thực cho toàn bộ API.

---

## 7. Cổng Nghiệm Thu Gate 1 Trên Bo Mạch Jetson Thật (`tegrastats`)

Theo dõi bằng `sudo tegrastats --interval 1000` khi chạy 1 Camera @ 12 FPS liên tục:
- **RAM hệ thống (`tegrastats`):** `< 5.5 GB / 8 GB`.
- **Nhiệt độ SoC (`tegrastats`):** `< 80°C`.
- **Fast-Path cảnh báo:** 3 keyframes mờ mặt `< 150 KB` qua `/ws/live` đạt `p95 <= 3.0s`.
- **Tỷ lệ che mặt (Double Face Blur):** `>= 95%` (fail-closed khi detector lỗi).
- **Chịu lỗi camera:** rút cáp mạng camera 10s rồi cắm lại → tự khôi phục luồng trong `<= 5s`.
- **Tự xóa 30 ngày:** kiểm tra tiến trình tự dọn định kỳ mỗi 6 giờ và dung lượng SQLite `runtime/events_queue.db`.
