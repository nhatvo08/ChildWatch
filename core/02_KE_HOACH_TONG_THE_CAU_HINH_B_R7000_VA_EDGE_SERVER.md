# KẾ HOẠCH TỔNG THỂ CẤU HÌNH B — MÁY CHỦ BIÊN CỤM TRƯỜNG (`LEGION R7000 RTX 4060 8GB` & `SFF EDGE SERVER + UPS` — PHIÊN BẢN v2.0)

> **Định vị triển khai *(Khuyến nghị chủ lực — Tối ưu nhất về Hiệu năng/Chi phí)*:** Giám sát tập trung **`8 Camera IP @ 12–15 FPS`** *(hoặc tối đa **`10 Camera @ 12 FPS`** trên Ubuntu Server Headless)* bao phủ hành lang dài tới `20 mét`, chiếu nghỉ cầu thang, nhà xe và sân trường vừa trên **1 máy chủ biên nội bộ duy nhất**. Toàn bộ định mức hiệu năng lõi lập từ **số liệu `(Đo thật)` trực tiếp trên `AMD Ryzen 7 8745H + RTX 4060 Laptop GPU (8,188 MiB)`**, bổ sung **Kênh W Hung khí tùy chọn**, **Fast-Path vs Async Clip**, **3 mức cảnh báo + SLA trực ban**, **Vòng học lại an toàn (Golden Set + Shadow 7 ngày)** và **Kiến trúc mở rộng Đa cụm**.

---

## 1. Giải trình Kỹ thuật từ Số Đo Thật: Vì sao Cấu hình B Là Lựa chọn Số 1?

Dựa trên phép đo `(Đo thật)` trên `Legion R7000 2024` (`PyTorch 2.11 + CUDA 12.8 FP16`, đo trọn gói CPU ↔ GPU ↔ CPU):

1. **Khung chữ nhật 16:9 `960×544` ở `batch = 4` là "Điểm Ngọt Phần Cứng" (`154.2 FPS` đo thật):**
   * Tăng **2.27 lần diện tích điểm ảnh thực** so với `640×360` bên trong ô vuông `640×640`, giữ rõ khớp cổ tay và tư thế đầu ở tầm xa **`15 – 20 mét`**.
   * Đo thật trên `RTX 4060`: `batch = 4` đạt **`25.95 ms/lô` (`154.2 FPS`)**, còn `batch = 8` mất `51.65 ms/lô` (`154.9 FPS` — đã bão hòa bus `128-bit`). Khóa **`Dynamic Batch = 1..4`** cho thông lượng tối đa và giảm một nửa độ trễ chờ gom khung.
2. **Chốt `VideoMAE-v2-Small (22.5M)` (`12.67 ms` đo thật) làm Mặc định R&D/Pilot & Định sẵn Đường Chuyển đổi Thương mại Sạch Bản quyền:**
   * Trên chuỗi `16×224×224`, `VideoMAE-v2-Small` chỉ tốn **`12.67 ms/cặp` (`P95 = 15.36 ms`)** và **`230 MB`** bộ nhớ — nhanh gấp **2.47 lần** bản `Base` (`31.25 ms`, `522 MB`).
   * Kết hợp **`DyadGCN-Lite` (`2.67 ms/cặp` đo thật)**, trọn gói Tầng 2 chỉ tốn **`15.34 ms/cặp`** (`~65 cặp/giây`), dư sức gánh giờ ra chơi cao điểm mà không nghẽn GPU.
   * *Lưu ý bản quyền trọng số trước thương mại hóa:* Mã nguồn `VideoMAE-v2` là `MIT`, nhưng **pretrained weights trên Hugging Face mang giấy phép `CC-BY-NC-4.0` (phi thương mại)**. Do đó bản đóng gói thương mại (Giai đoạn 2) tách sẵn 3 đường sạch bản quyền: *(a)* dùng nhánh `DyadGCN-Lite` thuần nếu Ablation đạt; *(b)* thay Tầng 2B sang backbone trọng số thương mại như **`MoViNet` (`Apache-2.0`)** hoặc **`Swin3D-T / MViTv2-S` (`torchvision BSD-3`)** (đo lại benchmark); hoặc *(c)* xin cấp phép thương mại từ OpenGVLab.
3. **Dư biên tài nguyên để chạy `NVENC` Mờ mặt Kép (`< 120 ms`) & Kênh W Hung khí Tùy chọn:**
   * Khi chốt sự kiện, GPU chạy **`YuNet` (OpenCV Zoo — `MIT` sạch thương mại; `SCRFD-500M` chỉ dùng ở R&D)** hợp nhất vùng đầu Pose (`~50–70 ms` cho 60–90 frame) và mã hóa bằng phần cứng **`h264_nvenc`** (`< 40 ms`) ra clip `1080p` che kín `≥ 95%` khuôn mặt với `~0%` CPU.
   * Phần VRAM trống (`> 4.5 GB`) và GPU trống (`~30–40%` sau biên dịch TensorRT) cho phép bật **Kênh W — Phát hiện Hung khí (`Off-by-Default`)** chạy **cách nhịp 2–3 frame chỉ trên ROI cắt quanh người/nhóm tương tác** bằng mô hình nhẹ (`YOLO26s-det` cho R&D hoặc `D-FINE-s / RT-DETR Apache-2.0` cho thương mại).
   * *Giới hạn vật lý minh bạch `(Chưa đo thật — benchmark Tuần 2)`:* Kênh W chỉ cam kết phát hiện vật thể nguy hiểm kích thước **`≥ 40 px`** trong cự ly **`≤ 8 – 10 mét`** (đạt mật độ `≥ 100 PPM` trên khung `1080p`), yêu cầu xác nhận **2 khung hợp lệ liên tiếp** gắn gần khớp cổ tay để lọc vật dễ nhầm (điện thoại, thước kẻ, chai nước, ô/dù).

---

## 2. Sơ đồ Luồng Xử lý Khép kín v2.0 & Bài toán Tải Đỉnh Giờ Ra Chơi

```text
[8 Cam @ 12-15fps (hoặc 10 Cam @ 12fps), H.264 1080p, GOP 1-2s, NTP <=100ms]
         │
         ▼
   MediaMTX RTSP Proxy (Đúng 1 phiên RTSP duy nhất vào mỗi camera/kênh NVR)
         ├──► WebRTC Passthrough màn hình phòng trực (0% CPU/GPU transcode, mTLS/RBAC)
         ├──► H264PacketRingBuffer 12-16s (~5 MB/cam = ~50 MB RAM - Chỉ remux khi lưu sự kiện)
         │
         ▼ (NVDEC phần cứng giải mã liên tục -> Giữ sạch DPB 100% + Tamper/Heartbeat Monitor)
   [TẦNG 0: NGỦ ĐÔNG SUY LUẬN GPU + GIÁM SÁT HẠ TẦNG]
   • Tamper Detection: So nền gốc -> Che/Xoay cam hoặc mất RTSP >15-60s gửi cảnh báo kỹ thuật riêng
   • Heartbeat 30s: Gửi trạng thái cam/GPU/RAM/SSD/UPS -> Mất >2 phút báo Quản trị
   • Vắng người: 1 FPS GPU (< 3% GPU) | Có người: 12-15 FPS ngay ở frame kế tiếp (0 ms vỡ hình)
         │
         ▼
   [TẦNG 1: POSE 960×544 (BATCH 1-4) + HÌNH HỌC THÍCH ỨNG + HÀNG ĐỢI TOP-32 CẶP]
   • YOLO26s-pose (R&D) / RTMO-s Apache-2.0 (Thương mại) FP16/TRT @ 960×544 (Đo thật PyTorch: 25.95 ms / batch 4)
   • Sàn phẳng (<=15m): Homography 4 điểm + Kalman Filter + Jump-Clamp
   • Dốc cầu thang / Ngoài 15m / Lớp đông: Tắt Homography phẳng -> Torso-Scale
   • DyadTube(min_id, max_id) -> S_prio (< 0.05 ms CPU) -> ActivePairROIBuffer (Top-32 cặp × 24 slot = 115.5 MB RAM)
         │
         ├──────────────────────────┬─────────────────────────────────────┬──────────────────────────────────────┐
         ▼ (Kênh F: Té ngã)         ▼ (Kênh K: Động năng cao)             ▼ (Kênh B: Ép góc >=3s / Vây >=3)      ▼ (Kênh W Tùy chọn)
   Sụt thân dọc nhanh +             │                                     │                                     Weapon Detector trên ROI
   Nằm bất động >= 1.2s             └──────────────────┬──────────────────┘                                     người (cách nhịp 2-3 frame,
         │                                             ▼                                                        vật >=40px, cự ly <=10m)
         ▼                                [TẦNG 2: THẨM ĐỊNH CỬA SỔ TRƯỢT 3.0-3.2s]                              Xác nhận 2 khung liên tiếp
   VideoMAE-v2-Small /                    ├─► Chuẩn hóa theo thời gian thực (stride = 0.5s, có sẵn 1.5s tiền sự kiện)        │
   MoViNet thương mại                     ├─► 2A: DyadGCN-Lite (Đo thật: 2.67 ms/cặp)                                        │
   FALL vs Buộc dây giày                  ├─► 2B: VideoMAE-v2-Small R&D (Đo thật: 12.67 ms) / MoViNet Apache-2.0             │
         │                                └─► [Âm thanh]: TẮT MẶC ĐỊNH (chỉ thử nghiệm khi có phê duyệt pháp lý)             │
         │                                             │                                                                     │
         ▼                                             ▼                                                                     ▼
     RED_FALL                             [TẦNG 3: NHÂN QUẢ HẬU VA CHẠM & PHÂN 3 MỨC]                                 RED_CRITICAL
   (Báo y tế ngay)                        • t + 1.0s (Cửa sổ 1: 1.5s trước + 1.0s đầu): Bật YELLOW_WATCH nội bộ       (Bỏ qua chờ Veto,
                                          • [t + 1.0s .. t + 2.5s] (Cửa sổ 2 chồng lấp, stride 0.5s + Kalman 1.5s):   báo khẩn cấp ngay!)
                                            1. Co-Walking / Đổi vai đối xứng ───► ĐÓNG CA (ĐÙA GIỠN)                         │
                                            2. Mơ hồ / Điểm cao 1 lần ──────────► YELLOW_REVIEW (Không còi,                  │
                                               max 10-15 mục/ngày, SLA 24h, tồn 7 ngày báo BGH)                              │
                                            3. Bất đối xứng / Co thủ / Vây kín 2 cửa sổ ─► RED_CONFIRMED (2.5-3.0s)          │
                                                       │                                                                     │
         ┌─────────────────────────────────────────────┴─────────────────────────────────────────────────────────────────────┘
         ▼ (FAST-PATH <= 3.0s, TLS 1.3/mTLS)                                         ▼ (ASYNC BACKGROUND < 120 ms)
   Mờ mặt kép 2-3 Keyframes (<150 KB)                                        GPU YuNet (MIT) + Pose Mờ mặt Kép >=95% (~50-70 ms)
   -> Push ĐT Giám thị đi tuần + WebRTC phòng trực                           -> h264_nvenc MP4 6s 1080p (< 40 ms, ~0% CPU)
   -> Chưa bấm "Đã nhận" sau 60s -> Chuyển người dự phòng                    -> Mã hóa AES-256 + Audit Log bất biến (>=12 tháng)
   -> Mất mạng: Hàng đợi SQLCipher AES-256 >= 24h tự gửi bù                  -> Auto-Purge 14-30 ngày (gồm cả kho đặc trưng học)
         │
         ▼ (Giám thị gán 1 trong 3 nhãn huấn luyện tường minh / Báo bỏ sót)
   [VÒNG HỌC LẠI AN TOÀN]: Cấp 1 (Tinh chỉnh ngưỡng vùng hàng tuần) | Cấp 2 (Tinh chỉnh lớp cuối + Tập Neo + Bộ Vàng + Shadow 7 ngày + Duyệt + Rollback)
```

### Tính Toán Tải GPU Đỉnh Giờ Ra Chơi (`8 Camera @ 12 FPS = 96 FPS` Thức 100%)

1. **Tầng 1 Pose (`96 FPS = 24 lô batch=4 / giây`):**
   * Trên `PyTorch FP16` `(Đo thật)`: `24 × 25.95 ms = 622.8 ms/s` (**`62.3%` GPU**).
   * Khi biên dịch sang **`TensorRT FP16`** *(ước tính thận trọng tăng tốc ~1.25–1.35×)*: giảm xuống khoảng **`~46% – 50%` GPU**.
2. **Tầng 2 Thẩm định (`8 cặp kích hoạt đồng thời trong cùng 1 giây`):**
   * `(Đo thật)`: `8 × (2.67 + 12.67) ms = 122.7 ms/s` (**`12.3%` GPU**).
3. **Kênh W Hung khí Tùy chọn *(nếu bật — chạy cách nhịp mỗi 3 frame = `32 FPS` tổng, lô 4 = `8 lô/giây`)*:**
   * Dự kiến `~8 × 12–15 ms = ~96–120 ms/s` (**`~10–12%` GPU**, `(Chưa đo thật — cần đo benchmark Tuần 2)`).
4. **Tổng tải đỉnh giờ ra chơi (TensorRT FP16):** **`~58% – 62%` GPU** (mặc định không Kênh W) hoặc **`~68% – 74%` GPU** (khi bật Kênh W) — luôn còn vùng đệm an toàn `25% – 40%` GPU cho Worker `YuNet` và chống rớt khung!

### Bảng Ngân sách VRAM & RAM Cấu hình B (Có Dự phòng Rộng rãi)

| Thành phần Hệ thống | Chế độ / Ghi nhận | VRAM GPU (`8.0 GB`) | RAM Hệ thống (`16 / 32 GB`) |
| :--- | :--- | :---: | :---: |
| **Nền Hệ điều hành & Driver** | Win11 `(Đo thật: 814 MB)` \| Ubuntu Headless `~220 MB` | `0.22 – 0.82 GB` | `1.5 – 5.5 GB` |
| **NVDEC + NVENC (8 – 10 luồng `1080p`)** | Giải mã liên tục giữ sạch DPB | `~0.50 – 0.65 GB` | `~0.15 GB` |
| **Tầng 1: `YOLO26s-pose` / `RTMO-s` (`960×544`, Batch 4) + CUDA Context** | `(Đo thật trên Win11: +722 MB)` | `~0.72 GB` | `~0.35 GB` |
| **Tầng 2A: `DyadGCN-Lite` (`1.64M` params, cửa sổ `3.2s` chuẩn hóa)** | FP16 / TRT FP16 (tự nội suy theo FPS) | `~0.08 GB` | `~0.05 GB` |
| **Tầng 2B: `VideoMAE-v2-Small` (R&D) / `MoViNet` (Thương mại)** | `(Đo thật PyTorch: 0.23 GB)` \| Dự phòng TRT | `~0.45 – 0.90 GB` | `~0.20 GB` |
| **Kênh W Tùy chọn: Weapon Detector (`D-FINE-s / YOLO26s-det`)** | `Off-by-Default` *(nếu bật — dự phòng)* | `0.00 – 0.45 GB` | `~0.10 GB` |
| **Worker Mờ mặt Kép (`YuNet MIT` / `SCRFD` R&D) + Render PDF nền** | Chạy bất đồng bộ khi chốt sự kiện | `~0.08 GB` | `~0.20 GB` |
| **`MediaMTX` + FastAPI (mTLS) + `SQLCipher` Queue 24h + `Tamper` + `ActivePairROIBuffer` (`Top-32`)** | `32 cặp × 24 slot = 115.5 MB` | `0.00 GB` | `~1.55 GB` |
| **TỔNG ĐỈNH THỰC TẾ (Ubuntu Headless / Win11, kể cả bật Kênh W)** | **0 lần nạp/xả model** | **`~2.5 – 3.75 GB / 8.0 GB`** | **`~4.1 – 8.1 GB / 16+ GB`** |
| **VÙNG ĐỆM AN TOÀN CÒN TRỐNG** | Chống tràn bộ nhớ 24/7 | **`> 4.2 GB` VRAM trống** | **`> 7.9 GB` RAM trống** |

---

## 3. Chỉ tiêu Mục tiêu `(Mục tiêu sau hiệu chuẩn Pilot)` & Kiến trúc Mở rộng Đa Cụm

### 3.1. Bộ Chỉ tiêu Mục tiêu Kỳ vọng (Cấu hình B)

| Hạng mục Đánh giá | Mục tiêu Kỳ vọng | Cơ chế Kiểm chứng & Bảo đảm |
| :--- | :--- | :--- |
| **Thông lượng chịu tải 100% giờ ra chơi** | **`8 cam @ 12–15 FPS`** *(hoặc `10 cam @ 12 FPS` Ubuntu)* | Kiểm chứng từ mốc `(Đo thật)` `25.95 ms / batch 4` trên RTX 4060 & `TC-01`. |
| **Độ trễ Fast-Path & Gửi bù mất mạng** | **`p95 ≤ 2.5 – 3.0 giây`** tới ĐT giám thị; tỷ lệ chuyển phát **`≥ 99%`** | Tách Fast-Path `< 150 KB` khỏi Async Clip + `SQLCipher AES-256` đệm `≥ 24h`. |
| **Mục tiêu Độ chính xác (`≤ 20 m`)** | **Recall `≥ 88%`**, **F1 `91% – 94%`** *(Recall trường mới `≥ 85%`)* | Đánh giá trên tập độc lập **`≥ 100` ca dương tính** (`0% Data Leakage`). |
| **Mục tiêu Lọc Đánh giỡn & Báo Đỏ giả** | Lọc đánh giỡn **`≥ 91%`**; sau `Shadow Mode` 14 ngày: **`≤ 0.3–0.5 lần/ngày / cụm 8 cam`** | `Kalman Co-Walking Veto` + hàng chờ `YELLOW_REVIEW` + hiệu chuẩn ngưỡng từng góc. |
| **Độ bền & Bảo mật Vận hành** | Soak Test **`72h–168h`** (`RAM leak ≤ 2%`, `< 80°C`), mờ mặt **`≥ 95%`** | `Heartbeat 30s`, `Tamper ≤ 60s`, `mTLS + AES-256`, `UPS đồng bộ 3 mắt xích ≥ 30 phút`. |

### 3.2. Kiến trúc Mở rộng Đa Cụm (Tùy chọn cho Trường Lớn `16 – 32+ Camera`)
Khi một trường lớn cần giám sát nhiều hơn 8–10 camera, **không dồn quá tải lên 1 máy** mà ghép tuyến tính nhiều `SFF Edge Box` (mỗi hộp phụ trách 1 khu nhà 8–10 cam) nối về **1 Máy quản trị nội bộ nhẹ (Central Dashboard / Aggregation Node)** qua mạng LAN trường học (`TLS 1.3 + mTLS`):
- **Tương quan đa camera (Multi-Camera Correlation):** Nếu 2 camera trùng góc nhìn ở 2 hộp khác nhau cùng báo trong cửa sổ `≤ 5 giây`, hệ thống gộp thành **1 sự kiện duy nhất** để chống quá tải trực ban và nâng độ chắc chắn.
- **Quản trị đội thiết bị tập trung:** Theo dõi `Heartbeat`, `Tamper`, báo cáo cuối ngày, hàng chờ `YELLOW_REVIEW` theo phân quyền từng khu vực (`RBAC`), và đẩy gói cập nhật mô hình có chữ ký số (**`Signed OTA`** chống hạ cấp).
- **Tính độc lập sống còn:** Khi mất kết nối tới nút quản trị trung tâm, từng `SFF Edge Box` vẫn hoạt động và lưu trữ độc lập 100% trong `≥ 24 giờ`.

---

## 4. Tách Bạch Phần cứng Phát triển (`R7000`) & Phần cứng Lắp Cố định (`SFF + UPS 3 Mắt xích`)

### 4.1. Giai đoạn R&D & Pilot Đầu tiên: Tận dụng `Legion R7000 2024` Sẵn có (`0đ`)
Áp dụng bắt buộc **4 Quy tắc Cứng hóa** khi chạy Pilot nhiều ngày trên laptop:
1. Bật **Lenovo Conservation Mode (khóa sạc pin `60%`)** chống phồng pin.
2. Chạy **Ubuntu Server 24.04 LTS** (hoặc tắt tự khởi động lại Windows Update).
3. Khóa chế độ **Balanced (`~65W TGP`)**, mở hé màn hình + kê đế thoáng gió, giữ nhiệt GPU `< 80°C`.
4. Chạy dưới **`systemd` + Watchdog** tự phục hồi luồng RTSP `≤ 30–60 s`.

### 4.2. Giai đoạn Lắp Cố định 24/7 cho Trường học (`SFF Edge Server + UPS 1500–2000VA Đồng bộ`)
1. **Khuyên dùng số 1 — `Custom SFF Edge Server RTX 4060 8GB + UPS 1500–2000VA`:**
   * `i5-12400F / R5 5600` + **`32GB RAM`** + **`RTX 4060 8GB Desktop (115W Ada)`** + `NVMe 512GB` + Vỏ lọc bụi + Nguồn **`550W 80+ Bronze/Gold`** + **`UPS 1500–2000VA` (2–3 bình 12V 9Ah)**.
   * *Vì sao chọn `RTX 4060 8GB Ada` hơn `RTX 3060 12GB`?* Thực tế hệ thống dùng `~2.5–3.75 GB VRAM` nên `8 GB` đã dư gấp đôi, trong khi `RTX 4060` xử lý FP16 nhanh hơn, có `NVENC` thế hệ 8 và mát hơn hẳn (`115W` vs `170W`).
   * **Ngân sách minh bạch (đã gồm `UPS 1500–2000VA` đủ tải 30 phút):** Mới 100% chính hãng **`~21.0 – 25.0 triệu VNĐ`** | Tối ưu chi phí (GPU lướt còn BH hãng) **`~17.5 – 20.5 triệu VNĐ`**.
2. **Khuyên dùng số 2 (Khay tủ Rack mỏng) — `Compact SFF (Nguồn SFX ≥ 450W) + RTX 4060 Low-Profile 8GB + UPS 1500–2000VA` (`~22.0 – 26.0 triệu VNĐ`):** Bắt buộc nguồn chuẩn `SFX/TFX/ATX ≥ 450W` có dây `PCIe 8-pin` (tuyệt đối không gắn vào máy bộ văn phòng nguồn `180–260W`).
3. **Bắt buộc đấu nối `UPS 1500–2000VA` đồng bộ 3 mắt xích:** Tổng tải thật của 3 mắt xích (**Máy chủ SFF `~115–140W` + Switch PoE cấp nguồn 8–10 camera `~60–85W` + Router/AP Wi-Fi nội bộ `~10–15W`**) đạt **`~190–240W`**. Phải dùng **`UPS 1500–2000VA`** mới duy trì thực tế **`≥ 30 phút`** kể cả sau 1–2 năm suy hao pin (`UPS 1000VA` phổ thông chỉ trụ `~12–20 phút`, dễ trượt `TC-05`), kèm `BIOS Restore on AC Power Loss` để tự vận hành lại 100% sau cúp điện dài.

---

## 5. Chiến lược Kiểm chứng Ablation & Lộ trình Triển khai Thực tế (Chia Rõ 3 Giai đoạn Khả thi)

### Giai đoạn 1A — Bản MVP Kỹ thuật & Kiểm thử Lab (Tuần 1 – 12)
* **Tuần 1 – 3 (Hạ tầng & Đo chuẩn TensorRT):** Dựng `MediaMTX` 1-phiên RTSP, giải mã giữ sạch `DPB`, xuất TensorRT FP16 `batch 1–4` đối chiếu mốc PyTorch `25.95 ms` (và đo thực tế Kênh W hung khí nếu trường yêu cầu); dựng công cụ chấm 4 điểm gạch lát nền (`Homography Kalman ≤ 15m` vs `Torso-Scale` cầu thang) + `Tamper Detection` + `Heartbeat 30s`.
* **Tuần 4 – 5 (Hoàn thiện Bản `MVP-1` Đầy đủ Lớp Vận hành & Bảo mật):** Chạy thông suốt 8 cam với `Pose + Homography Kalman + DyadGCN-Lite (2.67 ms) + Co-Walking Veto + 3 mức cảnh báo (SLA 60s/24h) + Fast-Path Push + YuNet (MIT) mờ mặt kép + h264_nvenc + Offline SQLCipher AES-256 24h`.
* **Tuần 6 – 8 (Dữ liệu Học đường VN An toàn & Tập Kiểm thử Độc lập):** Quay `400–500 clip` đối xứng có nệm bảo hộ dày `≥ 10–15 cm` (bổ sung kịch bản mô hình hung khí nhựa/gậy xốp & vật dễ nhầm nếu bật Kênh W), phân tách bản quyền Dataset Nhóm A/B, kiểm tra `0% Data Leakage` (`pHash` + `Actor/Corridor Disjoint`) và đồng thuận gán nhãn `Cohen's κ ≥ 0.80` cho ca mơ hồ.
* **Tuần 9 – 10 (Huấn luyện Tầng 2B & Chốt Bảng Ablation 5 Mốc):**
  Đối chiếu định lượng công bằng trên cùng tập `VN School Locked Test`:
  1. *Mốc A1:* Chỉ `DyadGCN-Lite + Co-Walking Veto` (`2.67 ms`).
  2. *Mốc A2:* Chỉ Tầng 2B (`VideoMAE-v2-Small` R&D hoặc `MoViNet` thương mại) trên ROI RGB tự nhiên `+25%` biên (`12.67 ms`).
  3. *Mốc A3:* Hợp nhất `DyadGCN-Lite + Tầng 2B` (`15.34 ms`) — chỉ giữ song song 2 nhánh nếu tăng rõ rệt (`≥ +2.0%` F1 hoặc giảm mạnh báo giả đánh giỡn).
  4. *Mốc A4:* Đối chiếu ROI tự nhiên vs làm mờ nền và `Small (12.67 ms)` vs `Base (31.25 ms)`.
  5. *Mốc A5 (nếu bật Kênh W):* Đo `mAP@0.5` & tỷ lệ báo giả vật giống hung khí ở cự ly `≤ 10 m`.
* **Tuần 11 – 12 (Soak Test `72 Giờ`, Nghiệm thu Kỹ thuật Lab `TC-01`–`TC-10` & Hồ sơ Pháp lý):** Chạy Soak Test `72h`, kiểm chứng toàn bộ bài test hạ tầng/bảo mật/rút điện `UPS 1500–2000VA` (`TC-01`–`TC-10`) trong phòng Lab và nộp thẩm định hồ sơ pháp lý (`DPIA` theo `Luật 91/2025/QH15` + tham vấn `QĐ 33/2026/QĐ-TTg`).

### Giai đoạn 1B — Chạy thử `Shadow Mode` 14 Ngày học tại Trường Thí điểm (Tuần 13 – 16 / Tháng 4)
* **Điều kiện mở cổng:** Hoàn tất rà soát pháp lý & phê duyệt lắp đặt của Ban giám hiệu **trước khi chạy thử (kể cả tắt còi)**.
* Lắp đặt cụm 8 cam, hiệu chuẩn thực địa, chạy đủ **`14 ngày học` (`~3 tuần lịch`, `TC-11`)** không phát còi, gắn nhãn hằng ngày và đối chiếu sổ sự việc của trường để tinh chỉnh ngưỡng khu vực. **Chỉ bật cảnh báo chính thức sau phê duyệt bằng văn bản của Ban giám hiệu.**

### Giai đoạn 2 — Cứng hóa Thương mại & Mở rộng Đa Trường (Tháng 5 – Tháng 6+)
* **Sạch 100% Bản quyền Trọn Bộ (Mã nguồn + Trọng số + Dataset):**
  1. **Tầng 1 Pose & Kênh W:** Chuyển sang **`RTMO-s / RTMO-m` (`Apache-2.0`)** và **`D-FINE-s` (`Apache-2.0`)**.
  2. **Mờ mặt kép:** Chốt dùng **`YuNet` (OpenCV Zoo — `MIT` cả code & weights)**, loại bỏ hoàn toàn trọng số phi thương mại của `SCRFD-500M`.
  3. **Tầng 2B Video:** Thay trọng số `VideoMAE-v2` (`CC-BY-NC-4.0`) bằng **`MoViNet` (`Apache-2.0`) / `Swin3D-T` (`BSD-3`)** (đo lại benchmark), hoặc vận hành nhánh **`DyadGCN-Lite` thuần** nếu Ablation đạt, hoặc ký cấp phép thương mại với OpenGVLab.
  4. **Dữ liệu huấn luyện:** Chỉ huấn luyện lại bản thương mại bằng **Dataset Nhóm A hợp pháp** (loại bỏ hoàn toàn `RWF-2000`, `SCVD`, `RLVS`, `UBI-Fights`, `AIRTLab` chưa có văn bản cấp phép thương mại, `URFall`, `Le2i`).
* **Mở rộng Tập Kiểm thử & Nghiệm thu Thống kê:** Nâng tập kiểm thử độc lập lên tối thiểu **`≥ 100` ca dương tính + `≥ 100` ca ngã + `≥ 300` mẫu âm khó + `≥ 8–10 giờ` nền giờ ra chơi**, chạy Soak Test `168 giờ`.
* **Đóng gói Sản phẩm:** Lên thùng **`SFF RTX 4060 + UPS 1500–2000VA đồng bộ 3 mắt xích`**, kích hoạt vòng học lại cấp 2 (`Tập Neo + Bộ Vàng + Shadow 7 ngày + Signed OTA`), và sẵn sàng ghép nhiều Edge Box qua Dashboard Đa cụm.
