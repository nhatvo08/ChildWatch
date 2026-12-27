# Triển Khai Jetson Orin Nano Super (8GB, JetPack 6) + Camera IP + Thông Báo 100% Nội Bộ LAN (`ntfy` + PWA)

> **Trạng thái hiện tại:** `CHƯA KIỂM CHỨNG TRÊN JETSON` — toàn bộ mã nguồn runtime, bộ đóng gói, tự kết nối lại RTSP, NVDEC GStreamer, TensorRT FP16 disk cache, cảnh báo mất camera `>= 60s`, máy chủ `ntfy` 100% nội bộ LAN và PWA điện thoại/PC đã kiểm thử 2 vòng trên máy phát triển, sẵn sàng nạp lên **NVIDIA Jetson Orin Nano Super Developer Kit**.

---

## 1. Kiến Trúc Chạy 24/7 — 100% Nội Bộ LAN (Không Cần Internet)

```text
[Camera IP PoE — H.264 720p @ 12–15 FPS, tắt âm thanh]
        │ (RTSP TCP)
        ▼
[Jetson Orin Nano Super 8GB — JetPack 6.1/6.2, SSD NVMe, 25W/MAXN Super, Headless]
  ├── mediamtx.service (:8554) ──► Proxy nội bộ rtsp://127.0.0.1:8554/cam1
  ├── ntfy.service     (:8090) ──► Máy chủ Push Notification 100% nội bộ LAN
  └── safecam.service  (:8000) ──► FastAPI + 4 ONNX (TensorRT FP16 Cache) + Double Face Blur + SQLite 30 ngày
        │
        ├──► Điện thoại Android / iOS (App ntfy miễn phí kết nối http://<IP-Jetson>:8090)
        │      • Khóa màn hình vẫn nổ chuông ngay (< 2s) + hiển thị ảnh mờ mặt < 150 KB
        │      • Chạm thông báo mở thẳng trang Xác minh (/events/) xem clip 6s mờ mặt
        │
        └──► Máy tính phòng giám thị & Điện thoại (Web / PWA http://<IP-Jetson>:8000/)
               • Xem trực tiếp mờ mặt + Chuông báo trực tiếp + Tách riêng Chờ xác minh & Lịch sử đã xác nhận
```

---

## 2. Chuẩn Bị Phần Cứng (NVIDIA Jetson Orin Nano Super Developer Kit)

1. **Lưu trữ bắt buộc:** Gắn **SSD M.2 NVMe** (`>= 128 GB`) và flash **JetPack 6.1 / 6.2** (Ubuntu 22.04, Python 3.10) lên NVMe — không chạy OS/SQLite trên microSD.
2. **Chế độ công suất & làm mát:** Bật `25W` hoặc `MAXN Super` (`sudo nvpmodel -m 2 && sudo jetson_clocks`) và chuyển chế độ không màn hình (`sudo systemctl set-default multi-user.target`) để giữ RAM `< 5.5 GB / 8 GB`.
3. **Đồng hồ & Nguồn:** Gắn **Pin RTC CR1220**, chạy `chrony` NTP (`offset <= 100 ms`), cấp nguồn qua **UPS 1000VA**.
4. **Camera IP:** Cắm cáp mạng Ethernet/PoE, gán **IP tĩnh** (ví dụ `192.168.1.50`), bật luồng RTSP **H.264 `1280×720` @ `12–15 FPS`**, **tắt micro/âm thanh**.
5. **KHÔNG cài Node.js, KHÔNG cài PyTorch/Ultralytics trên Jetson:**
   - Giao diện Web/PWA đã xuất tĩnh trong `frontend/out/`.
   - Cả 4 model (`pose_672x384.onnx`, `dyadgcn_lite.onnx`, `videomae_v2_small.onnx`, `yunet_mit.onnx`) chạy trực tiếp qua `onnxruntime-gpu` (`TensorrtExecutionProvider` FP16 + cache trên NVMe `models/trt/ort_cache/`).

---

## 3. Đóng Gói Trên Máy Phát Triển & Cài Lên Jetson Orin Nano Super

### Bước 1 — Tạo gói runtime gọn nhẹ trên máy phát triển
```powershell
python deploy/jetson/package_for_jetson.py
# Tạo:
#   runtime/jetson_bundle/childwatch_jetson_runtime.tar.gz
#   runtime/jetson_bundle/SHA256SUMS
```

### Bước 2 — Chuyển gói sang Jetson & chạy trình cài đặt tự động
```bash
scp runtime/jetson_bundle/childwatch_jetson_runtime.tar.gz runtime/jetson_bundle/SHA256SUMS user@<jetson-ip>:/tmp/

# Đăng nhập SSH vào Jetson:
cd /tmp && sha256sum -c SHA256SUMS
sudo mkdir -p /opt/childwatch-runtime
sudo tar -xzf childwatch_jetson_runtime.tar.gz --strip-components=1 -C /opt/childwatch-runtime
cd /opt/childwatch-runtime
sudo bash deploy/jetson/install_jetson.sh
```

### Bước 3 — Cài `onnxruntime-gpu` cho JetPack 6 (chỉ chạy 1 lần)
```bash
# Ví dụ JetPack 6.1/6.2 (CUDA 12.6 — kiểm tra phiên bản đúng trên https://pypi.jetson-ai-lab.io):
sudo -u safecam /opt/childwatch-runtime/.venv/bin/pip install --no-cache-dir \
  onnxruntime-gpu --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
```

---

## 4. Cấu Hình Camera IP & Máy Chủ `ntfy` 100% Nội Bộ LAN

1. Gán IP tĩnh cho Jetson trên router trường (ví dụ `192.168.1.100`).
2. Chỉnh tệp cấu hình dịch vụ:
   ```bash
   sudo nano /etc/childwatch/childwatch.env
   ```
   Điền 2 dòng quan trọng nhất:
   ```env
   SAFECAM_CAMERA_RTSP=rtsp://admin:<mat_khau>@192.168.1.50:554/Streaming/Channels/101
   CHILDWATCH_PUBLIC_URL=http://192.168.1.100:8000
   CHILDWATCH_NTFY_URL=http://127.0.0.1:8090/childwatch-cam01
   CHILDWATCH_JETSON_NVDEC=true
   ```
3. Cập nhật `base-url` trong `/etc/childwatch/ntfy-server.yml`:
   ```bash
   sudo sed -i 's|http://127.0.0.1:8090|http://192.168.1.100:8090|g' /etc/childwatch/ntfy-server.yml
   ```
4. Khởi chạy cả 3 dịch vụ & kiểm tra trực tiếp:
   ```bash
   sudo systemctl restart ntfy.service mediamtx.service safecam.service
   sudo bash /opt/childwatch-runtime/deploy/jetson/verify_jetson_live.sh
   ```

---

## 5. Kết Nối Điện Thoại & Máy Tính (100% LAN, Không Cần Internet)

### A. Trên Điện Thoại Android / iOS (Nhận cảnh báo kể cả khi tắt màn hình)
1. Kết nối điện thoại vào Wi-Fi nội bộ trường học (cùng mạng LAN với Jetson).
2. Cài ứng dụng miễn phí **ntfy** (Google Play / App Store).
3. Mở **ntfy** → bấm **`+`** → tích chọn **"Sử dụng máy chủ khác (Use another server)"**:
   - **Server URL:** `http://192.168.1.100:8090`
   - **Topic name:** `childwatch-cam01`
   - Bấm **Subscribe** (cho phép quyền Thông báo / không giới hạn pin nền).
4. **Kiểm tra ngay:** Vào `http://192.168.1.100:8000/training/` trên máy tính và bấm **"Gửi tin nhắn thử"** (hoặc chạy `curl -X POST http://127.0.0.1:8000/api/v1/notifications/test`). Điện thoại sẽ đổ chuông ngay lập tức!
5. *(Khuyên dùng thêm)* Mở `http://192.168.1.100:8000/` bằng Chrome/Safari trên điện thoại → **Thêm vào màn hình chính (PWA)** để xem lại video mờ mặt & xác nhận sự kiện chỉ với 1 chạm.

### B. Trên Máy Tính Phòng Giám Thị (Windows / Mac / Linux)
- Mở trình duyệt tới `http://192.168.1.100:8000/` → bấm biểu tượng **Cài đặt ứng dụng (PWA)** trên thanh địa chỉ và bấm nút **"Bật chuông báo"** ở góc trên màn hình Giám sát.
- Hoặc mở thêm tab `http://192.168.1.100:8090/childwatch-cam01` để nhận thông báo đẩy `ntfy` ngay trên máy tính.

> **Lưu ý khi cần xem từ mạng 4G bên ngoài trường:** Không mở Port Forwarding cổng `8000` hay `8090` ra Internet; hãy cài **Tailscale VPN** trên Jetson và điện thoại được cấp quyền.

---

## 6. Cổng Nghiệm Thu Gate 1 Trên Bo Mạch Jetson Thật (`tegrastats`)

Theo dõi `sudo tegrastats --interval 1000` liên tục 24 giờ ở chế độ 1 Camera @ 12 FPS:
- **RAM (`tegrastats`):** `< 5.5 GB / 8 GB`, không tăng dần qua đêm.
- **Nhiệt độ SoC:** `< 80°C`.
- **Khởi động lại dịch vụ sau lần build cache đầu tiên:** `< 10 giây` (nhờ `models/trt/ort_cache/`).
- **Cảnh báo Fast-Path:** điện thoại nhận đẩy `ntfy` + ảnh mờ mặt `< 150 KB` trong `<= 3.0s`.
- **Chịu lỗi camera:** rút dây mạng camera `>= 60s` → điện thoại nhận báo *"Cần kiểm tra tín hiệu camera"*; cắm lại → tự kết nối lại `<= 5s`.
