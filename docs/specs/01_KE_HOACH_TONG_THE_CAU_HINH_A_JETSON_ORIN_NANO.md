# KẾ HOẠCH TỔNG THỂ CẤU HÌNH A — THIẾT BỊ BIÊN NHÚNG TIẾT KIỆM ĐIỆN (`JETSON ORIN NANO 8GB SUPER 25W` — PHIÊN BẢN v2.0)

> **Định vị triển khai:** Giám sát cụm **3 Camera IP Điểm nóng @ `12 FPS`** *(hoặc tối đa **4 Camera @ `10 FPS`**, bắt buộc chốt bằng phép đo `trtexec` Tuần 2 — `Chưa kiểm chứng`)* trong cự ly gần **`3 – 12 mét`** (chiếu nghỉ cầu thang, hành lang hẹp, nhà xe học sinh, góc khuất biệt lập) trên thiết bị nhúng tiêu thụ điện thấp (`15W – 25W`), chạy nội bộ 100% (Offline-First), tích hợp đầy đủ **Fast-Path vs Async Clip**, **3 mức cảnh báo**, **Tamper Detection**, **Heartbeat 30s**, **Offline Queue `AES-256` ≥ 24h** và **Mờ mặt kép `≥ 95%`**.

---

## 1. Giải trình Kỹ thuật: 5 Giới hạn Vật lý của Jetson Orin Nano 8GB Quyết định Thiết kế

Khác hoàn toàn máy chủ x86 có RAM và VRAM tách biệt, **NVIDIA Jetson Orin Nano 8GB (`25W Super`)** có 5 ràng buộc cứng rắn buộc thiết kế phải kỷ luật tuyệt đối (tuyệt đối không nhồi quá nhiều mô hình lên giấy rồi vỡ tải khi chạy thật):

1. **Bể Bộ nhớ Hợp nhất `8.0 GB LPDDR5` (`Unified Memory`, băng thông `68 – 102 GB/s`):**
   * Hệ điều hành JetPack, CUDA/TensorRT, giải mã video, hàng đợi Offline và toàn bộ mô hình AI chia sẻ chung `8.0 GB`.
   * *Bắt buộc:* Chạy **Ubuntu/JetPack Headless (`multi-user.target`, tắt hoàn toàn GUI để giải phóng `~865–950 MB`)**, cài toàn bộ OS, DB và clip sự vụ trên **ổ `SSD M.2 NVMe`** *(cấm ghi clip/DB lên thẻ `microSD` vì hỏng nhanh)*. **Chế độ chạy 24/7 khóa ở `25W`** (`MAXN SUPER` chỉ dùng thử nghiệm, tránh thermal throttling).
2. **Có `NVDEC` phần cứng nhưng KHÔNG CÓ `NVENC` phần cứng:**
   * Mọi thao tác làm mờ mặt rồi nén lại MP4 đều chạy trên 6 nhân CPU Arm Cortex-A78AE (`1.5 – 1.7 GHz`).
   * *Bắt buộc:* Tách tải **Fast-Path vs Async Clip**: ngay khi chốt sự kiện, chỉ làm mờ **2–3 ảnh tĩnh keyframes** và bắn ngay gói JSON (`< 150 KB`) để đạt độ trễ `≤ 3.0 s`; còn tác vụ chạy **`YuNet` (OpenCV Zoo — `MIT` sạch thương mại; `SCRFD-500M` chỉ dùng ở R&D)** làm mờ mặt kép + nén clip MP4 6s (`720p@10fps libx264 ultrafast`) đẩy sang **worker nền `nice -n 15`, khóa cứng tối đa `2 nhân CPU`** để 4 nhân còn lại giữ nhịp tracking thời gian thực.
3. **Không bật/tắt nóng `AVDISCARD_NONKEY` giữa chu kỳ GOP để tránh vỡ hình (`DPB Corruption`):**
   * Chip `NVDEC` (`nvv4l2decoder`) giải mã ngầm liên tục `10–12 FPS` (`< 2.5W`, `0%` CUDA) để giữ bộ đệm `DPB` sạch 100%; Tầng 0 chỉ **khóa cổng suy luận GPU AI ở `1 FPS`** khi vắng người và mở lên `10–12 FPS` ngay ở frame kế tiếp (`~83 ms`) không một vết vỡ khối.
4. **Không nhồi Kênh W Hung khí liên tục lên Orin Nano 8GB & Bắt buộc Đo `trtexec` Chốt Tải:**
   * Ngoại suy từ số liệu `(Đo thật)` trên `RTX 4060` (`YOLO26s-pose 672×384 batch=4` = `20.02 ms`; `VideoMAE-v2-Small` = `12.67 ms`): trên Orin Nano 8GB TensorRT FP16, một lô `batch=4` dự kiến quanh **`~42–55 ms`** và `VideoMAE-v2-Small` quanh **`~45–65 ms/cặp`** **`(Chưa kiểm chứng — bắt buộc đo `trtexec` ở Tuần 2)`**.
   * Dùng **TensorRT FP16** cho độ chính xác tối đa (chỉ cân nhắc INT8 cho Pose sau khi chứng minh Recall giảm `≤ 1–2 điểm %`). Tuyệt đối **tắt Kênh W Hung khí** trên Cấu hình A để bảo toàn tải đỉnh giờ ra chơi **`3 cam @ 12 FPS` (`36 FPS`)** hoặc tối đa **`4 cam @ 10 FPS` (`40 FPS`)**.
   * *Ghi chú trung thực về `672×384`:* Khung chữ nhật `672×384` (`258,048 px`) xóa bỏ `43.75%` viền đen thừa của ô vuông `640×640` và tăng `+12.0%` điểm ảnh thật so với `640×360`, tối ưu cho cự ly gần **`3 – 12 mét`** (không hứa vống cho sân rộng `> 15 m`).
5. **Giữ giờ chuẩn & Chống mất hình khi cúp điện:**
   * Bắt buộc lắp **pin RTC** trên bo mạch để giữ đúng giờ khi mất mạng/khởi động lại, kết hợp **NTP `≤ 100 ms`**.
   * **UPS dự phòng (chuẩn `1000VA`)** phải nuôi **đồng bộ cả 3 mắt xích** (`Jetson Orin Nano ~25W + Switch PoE 3–4 Camera ~25–35W + Router/AP nội bộ ~10W`, tổng tải `~60–70W`) tối thiểu **`30–45 phút`** kể cả sau 1–2 năm suy hao pin (chỉ lắp pin cho riêng Jetson thì camera mất điện vẫn mất hình 100%).

---

## 2. Sơ đồ Luồng Thực thi Khép kín & Ngân sách Bộ nhớ Hợp nhất `8.0 GB`

```text
[3 Cam @ 12fps (hoặc 4 Cam @ 10fps), H.264 1080p, GOP 1-2s, NTP <=100ms]
         │
         ▼
   MediaMTX RTSP Proxy (arm64 - Đúng 1 phiên RTSP vào mỗi camera/kênh NVR)
         ├──► H264PacketRingBuffer 12-16s (~5 MB/cam = ~20 MB RAM - Chỉ remux khi có sự kiện)
         │
         ▼ (GStreamer nvv4l2decoder giải mã liên tục giữ sạch DPB 100%, 0% tải CUDA)
   [TẦNG 0: NGỦ ĐÔNG SUY LUẬN GPU + TAMPER & HEALTH MONITOR]
   • Tamper Detection: So nền gốc ORB/Histogram -> Che/Xoay cam hoặc mất RTSP >15-60s báo kỹ thuật riêng
   • Heartbeat 30s: Gửi trạng thái cam, nhiệt độ, RAM/SSD, UPS -> Mất >2 phút báo Quản trị
   • Hành lang vắng: Đẩy 1 FPS vào GPU (< 5% GPU) | Có người: Mở 10-12 FPS ngay ở frame kế tiếp (0 ms vỡ hình)
         │
         ▼
   [TẦNG 1: POSE 672×384 + KALMAN SÀN PHẲNG / TORSO-SCALE + LỌC ƯU TIÊN TOP-12 CẶP]
   • YOLO26s-pose (R&D) / RTMO-s Apache-2.0 (Thương mại) TRT FP16 @ 672×384 (Batch 1-4)
   • Sàn phẳng (<=12m): Homography 4 điểm + Kalman Filter + Jump-Clamp
   • Dốc bậc cầu thang: Tắt Homography phẳng -> Tỷ lệ Chiều cao Thân (Torso-Scale)
   • DyadTube(min_id, max_id) -> S_prio (< 0.05 ms CPU) -> ActivePairROIBuffer (Top-12 cặp × 24 slot = 43.3 MB)
         │
         ├─────────────────────────┬──────────────────────────────────────┐
         ▼ (Kênh F: Té ngã đơn lẻ) ▼ (Kênh K: Xung đột động năng cao)     ▼ (Kênh B: Ép biên >=3s / Vây >=3)
   Sụt thân dọc nhanh +            │                                      │
   Nằm bất động >= 1.2 giây        └──────────────────┬───────────────────┘
         │                                            ▼
         ▼                             [TẦNG 2: THẨM ĐỊNH CỬA SỔ TRƯỢT 3.0-3.2s (GPU Semaphore = 1)]
   VideoMAE-v2-Small /                 • Chuẩn hóa theo thời gian thực (bất kể 10/12 FPS; stride = 0.5s, có 1.5s tiền sự kiện)
   Backbone thương mại                 • Nhánh 2A: DyadGCN-Lite (TRT FP16, dự kiến ~9-12 ms)
   Xác nhận FALL vs                    • Nhánh 2B (sau Ablation): VideoMAE-v2-Small R&D / MoViNet Apache-2.0 thương mại
   Ngồi buộc dây giày                    (16×224×224 TRT FP16, dự kiến ~45-65 ms/cặp - cần đo trtexec Tuần 2)
         │                                            │
         ▼                                            ▼
     RED_FALL                          [TẦNG 3: NHÂN QUẢ HẬU VA CHẠM & PHÂN 3 MỨC CẢNH BÁO]
   (Báo y tế ngay)                     • t + 1.0s (Cửa sổ 1: 1.5s trước + 1.0s đầu): Bật YELLOW_WATCH nội bộ
                                       • [t + 1.0s .. t + 2.5s] (Cửa sổ 2 chồng lấp, stride 0.5s + quỹ đạo Kalman 1.5s):
                                         1. Co-Walking Veto / Đổi vai đối xứng ──► ĐÓNG CA (ĐÙA GIỠN)
                                         2. Mơ hồ / Điểm cao 1 lần ──────────────► YELLOW_REVIEW (Không còi,
                                            hàng chờ max 10-15 mục/ngày, SLA duyệt 24h, tồn 7 ngày báo BGH)
                                         3. Bất đối xứng / Co thủ / Vây kín 2 cửa sổ ─► RED_CONFIRMED (2.5-3.0s)
                                                      │
         ┌────────────────────────────────────────────┴────────────────────────────────────────┐
         ▼ (FAST-PATH <= 3.0s, TLS 1.3/mTLS)                                                   ▼ (ASYNC BACKGROUND)
   Mờ mặt kép 2-3 Keyframes (<150 KB)                                            Worker nền (nice -n 15, 2 nhân Arm):
   -> Đẩy Push ĐT Giám thị (nhãn trung lập)                                      YuNet (MIT) + Pose Mờ mặt Kép >=95%
   -> Quá 60s chưa bấm "Đã nhận" -> Escalate dự phòng                            -> Nén MP4 6s (720p@10fps libx264)
   -> Mất mạng: Lưu hàng đợi SQLCipher AES-256 >= 24h trên NVMe                  -> Mã hóa AES-256 + Audit Log bất biến
      (Tự đồng bộ bù đúng thứ tự thời gian khi có mạng lại)                      -> Tự hủy sau 14-30 ngày (Auto-Purge)
```

### Bảng Ngân sách Bộ nhớ Hợp nhất `8.0 GB` (`8,192 MB` Unified LPDDR5) — Đã Tính Đủ Lớp Bảo mật & Vận hành

| Thành phần Hệ thống trên Jetson Orin Nano 8GB | Chế độ Vận hành | Bộ nhớ Hợp nhất | Ghi chú Kỹ thuật Thực tế |
| :--- | :--- | :---: | :--- |
| **Ubuntu / JetPack 6.x Headless** (`multi-user.target`) | Thường trực | `~850 MB` | Đã tắt hoàn toàn GNOME Desktop (tiết kiệm `~865–950 MB`) |
| **CUDA + cuDNN + TensorRT Runtime Context** | Thường trực | `~650 MB` | Khởi tạo cố định khi boot dịch vụ |
| **MediaMTX + NVDEC (4 luồng) + `H264PacketRingBuffer` 16s** | Thường trực | `~420 MB` | Giữ sạch `DPB` + đệm gói nén cho clip trước/sau sự kiện |
| **FastAPI (mTLS) + `SQLCipher AES-256` Queue + `Tamper/Heartbeat`** | Thường trực | `~220 MB` | Hàng đợi Offline `≥ 24h`, Audit Log, Watchdog |
| **Python Tracker + `ActivePairROIBuffer` (`Top-12 cặp × 24 slot`)** | Thường trực | `~500 MB` | Riêng `12 cặp × 3.61 MB = 43.3 MB` |
| **Tầng 1: `YOLO26s-pose` / `RTMO-s` (`672×384`, Batch 1–4)** | TensorRT FP16 | `~260 MB` | Không viền đen 16:9 |
| **Tầng 2A: `DyadGCN-Lite` (`1.64M` params, cửa sổ `3.2s` chuẩn hóa theo giây)** | TensorRT FP16 | `~75 MB` | Gồm trọng số + buffer đồ thị 2 người (tự nội suy theo FPS) |
| **Tầng 2B: `VideoMAE-v2-Small` (R&D) / `MoViNet` (Thương mại, `16×224×224`)** | TensorRT FP16 (`Semaphore = 1`) | `~550 MB` | Dự phòng rộng workspace TRT (đo PyTorch `230 MB`) |
| **Worker Nền: `YuNet` (`MIT`) / `SCRFD-500M` (R&D) + `libx264` + PDF** | Async (`nice -n 15`, 2 threads) | `~250 MB` | Chạy tách biệt luồng suy luận thời gian thực |
| **TỔNG ĐỈNH TẢI GIỜ RA CHƠI (4 CAM THỨC 100% + XUẤT CLIP)** | **0 lần nạp/xả model** | **`~3,775 MB` (`~3.69 GiB`)** | **Lưu trữ 100% trên SSD M.2 NVMe mã hóa AES-256** |
| **VÙNG ĐỆM AN TOÀN CÒN TRỐNG TRÊN 8 GB** | Chống OOM & phân mảnh 24/7 | **`~4,417 MB` (`> 4.3 GiB` dư)** | Ngưỡng đạt `TC-01 / TC-12`: tổng dùng **`< 5.5 GB`** (luôn còn dư **`> 30%`**) |

### Lược đồ JSON Chuẩn cho Fast-Path Sự kiện & Tín hiệu Heartbeat

```json
{
  "schema_version": "2.0",
  "type": "event.created",
  "event_id": "EVT-20261224-B2-0014",
  "device_id": "orin-nano-khuB-01",
  "camera_id": "CAM-STAIR-B2",
  "zone_type": "staircase_torso_scale",
  "level": "RED_CONFIRMED | YELLOW_REVIEW",
  "event_kind": "fight | bullying_corner | fall",
  "message": "Cần giáo viên xác minh tại Chiếu nghỉ Cầu thang B2",
  "scores": { "dyad_gcn": 0.86, "videomae_small": 0.89, "co_walking_veto": false },
  "timestamps": {
    "onset_utc": "2026-12-24T02:15:10.120Z",
    "sent_utc": "2026-12-24T02:15:12.680Z",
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
    "clip_state": "building_async",
    "auto_purge_days": 30
  },
  "model_version": "safecam-a-2.0.0+head.0"
}
```

---

## 3. Luồng đi Thực tế qua 5 Tình huống Trường học (Gồm Sự cố Hạ tầng)

1. **Hành lang giờ học vắng → Học sinh bất ngờ lao ra:** `nvv4l2decoder` vẫn giữ sạch `DPB`; khung `1 FPS` bắt thấy người → frame kế tiếp (`83 ms`) chạy thẳng `12 FPS`, **0 ms vỡ hình GOP**.
2. **Giờ tan học 25 học sinh + 2 nam sinh khoác cổ đùa giỡn:** `S_prio` loại `24` cặp đi bộ đều trong `0.04 ms`; 2 em khoác cổ bật `YELLOW_WATCH` ở `1.0s` rồi cười đi song song (`cos(v1, v2) = 0.94 > 0.70`) → **`Co-Walking Veto` đóng êm, 0 báo giả**.
3. **Ép góc / Chặn đánh thật tại chiếu nghỉ cầu thang (`≤ 8 m`):** Kênh B bắt áp sát `< 0.45 × chiều cao thân` ≥ 3s + 3 người quây → Tầng 2 xác nhận bất đối xứng qua 2 cửa sổ → **Fast-Path `2.6s`** đẩy Push + ảnh mờ mặt kép tới ĐT giám thị; quá 60s chưa bấm *"Đã nhận"* tự chuyển dự phòng; worker nền ghi clip MP4 `AES-256` xuống NVMe.
4. **Học sinh ngồi buộc dây giày vs Trượt ngã nằm bất động `≥ 1.2s`:** Kênh F kết hợp `VideoMAE-v2-Small` phân biệt rõ tư thế ngồi cúi có kiểm soát với té ngã bất động.
5. **Mất điện, đứt mạng hoặc học sinh cố tình đẩy lệch/che camera:**
   * *Đẩy lệch/che cam:* `Tamper Detection` phát hiện sai lệch ảnh nền trong `≤ 60 s` và gửi cảnh báo kỹ thuật riêng (tránh làm hỏng `Homography` gây báo giả).
   * *Đứt mạng:* Hộp vẫn suy luận 100%, lưu phiếu + clip vào hàng đợi `SQLCipher AES-256` (`≥ 24h`) trên SSD NVMe và tự gửi bù theo đúng thứ tự thời gian khi có mạng lại.
   * *Mất điện:* UPS đồng bộ nuôi tiếp `≥ 30 phút`; nếu cạn UPS, dịch vụ đóng gói dữ liệu dở dang, tắt an toàn và tự khởi động lại khi có điện; nếu hộp chết hẳn, dashboard quản trị báo mất **`Heartbeat` sau `≤ 2 phút`**.

---

## 4. Chỉ tiêu Mục tiêu `(Mục tiêu / Chưa kiểm chứng)` & Phương án Phần cứng

### 4.1. Chỉ tiêu Mục tiêu Kỳ vọng (Chốt qua Cổng `trtexec` Tuần 2 & `Shadow Mode` Tuần 13–16)
* **Tải đỉnh 100% giờ ra chơi:** `3 cam @ 12 FPS` (hoặc `4 cam @ 10 FPS`), dự toán bộ nhớ đỉnh `~3.8 GB` — ngưỡng đạt kiểm thử `TC-01 / TC-12`: **`< 5.5 GB / 8.0 GB` (còn dư `> 30%`)**, nhiệt độ SoC `< 80°C` qua Soak Test `72 giờ`.
* **Độ trễ Fast-Path:** `p95 ≤ 3.0 giây` (đo từ `onset` qua cửa sổ trượt chồng lấp `stride = 0.5 s` tới ĐT giám thị); tỷ lệ chuyển phát thành công (gồm cả gửi bù sau mất mạng) `≥ 99%`.
* **Độ chính xác mục tiêu (`3–12 m`, trên tập nghiệm thu độc lập `≥ 100` ca dương tính):** Recall xô xát/bắt nạt `≥ 85%`, F1 `88%–91%`, lọc đùa giỡn `≥ 88%`, che mờ khuôn mặt `≥ 95%`.
* **Báo động Đỏ giả vận hành:** Giai đoạn `Shadow Mode` `≤ 1.0 lần/ngày/cụm` → sau hiệu chuẩn `≤ 0.4–0.6 lần/ngày học / cụm 3–4 cam`.

### 4.2. Lưu ý Minh bạch Chi phí cho Cấu hình A (Cập nhật Giá 2026)
1. **`Jetson Orin Nano 8GB Super Dev Kit` + `NVMe 256GB` + vỏ + `Pin RTC`:** Giá nhập/xách tay `~10.5–12.5 triệu`, nhưng giá **nhà phân phối chính hãng có VAT tại VN năm 2026 lên tới `~18.5–21.5 triệu VNĐ`** (chưa gồm `UPS 1000VA` đồng bộ).
2. **`Seeed reComputer J3011` (Vỏ nhôm Fanless treo tường):** `~13.5–19.5 triệu VNĐ` — chỉ nên chọn khi bắt buộc lắp hộp kín không quạt ngoài hành lang nhiều bụi phấn.
3. **Khuyến nghị thay thế kinh tế (nếu đặt được ở phòng bảo vệ):** **`SFF PC Phổ thông (i3-12100F + RTX 3050 8GB + 16GB RAM + NVMe 512GB + UPS 1500VA)`** khoảng **`~14.5–17.0 triệu VNĐ`** — rẻ hơn Orin Nano VAT, có `NVENC`, đủ UPS nuôi 3 mắt xích `≥ 30 phút` và kéo khỏe `5–6 camera`.

---

## 5. Lộ trình Triển khai Thực tế cho Cấu hình A (12 Tuần MVP Lab + Tuần 13–16 Pháp lý & `Shadow Mode`)

### Giai đoạn 1A — MVP Kỹ thuật & Kiểm thử Lab (Tuần 1 – 12)
* **Tuần 1 – 2 (Cài JetPack 6 Headless trên NVMe, Pin RTC & Cổng `trtexec` Bắt buộc):** Tắt GUI, khóa `25W`, biên dịch `.engine` TensorRT FP16 cho `YOLO26s-pose / RTMO-s (672×384)`, `DyadGCN-Lite` và Tầng 2B (`VideoMAE-v2-Small` R&D / `MoViNet` thương mại), đo bằng `trtexec + tegrastats` để **chốt cứng 3 cam @ 12 FPS hay 4 cam @ 10 FPS**. *(Cổng đạt `TC-12`: không rớt khung, RAM `< 5.5 GB`, nhiệt `< 80°C`.)*
* **Tuần 3 – 4 (Hạ tầng `MediaMTX`, Giải mã Giữ sạch `DPB`, `Tamper`, `Heartbeat` & `Offline Queue`):** Dựng 1-phiên RTSP, cổng ngủ đông `1 FPS ↔ 12 FPS`, giám sát lệch góc camera (`≤ 60s`), `Heartbeat 30s`, `SQLCipher AES-256` đệm `24h` và bảo mật `TLS 1.3/mTLS`.
* **Tuần 5 – 6 (Bản `MVP-1` Chạy Sống):** Ghép `Pose + Homography Kalman / Torso-Scale + Top-12 + DyadGCN-Lite + Co-Walking Veto + Fast-Path Push (3 mức cảnh báo, SLA 60s/24h) + Worker nền YuNet (MIT) mờ mặt kép`.
* **Tuần 7 – 9 (Dữ liệu Hợp pháp An toàn & `Ablation Study` Tầng 2B):** Quay `400–500 clip` đối xứng có đệm bảo hộ (`≥ 10–15 cm`), tách Dataset Nhóm A/B theo [03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md](./03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md), chạy Ablation chốt giữ nhánh Tầng 2B hay tinh gọn về `DyadGCN-Lite` thuần.
* **Tuần 10 – 12 (Soak Test `72 Giờ` & Nghiệm thu Kỹ thuật Lab `TC-01`–`TC-10`, `TC-12`):** Chạy bền 72 giờ, kiểm tra rò rỉ RAM (`≤ 2%`), test rút điện `UPS 1000VA` đồng bộ 3 mắt xích `≥ 30 phút`, test đẩy lệch cam/ngắt mạng 24h, đồng thời chuẩn bị hồ sơ DPIA & pháp lý.

### Giai đoạn 1B — Pháp lý & Chạy thử `Shadow Mode` Hiện trường (Tuần 13 – 16 / Tháng 4)
* **Hoàn tất rà soát pháp lý `Luật 91/2025/QH15` & `QĐ 33/2026/QĐ-TTg` trước khi lắp chạy thử (kể cả tắt còi).**
* Lắp đặt, chấm 4 điểm sàn/cầu thang, chạy đủ **14 ngày học `Shadow Mode` (`~3 tuần lịch`, `TC-11`)** tắt còi tại trường để đo báo nhầm, đối chiếu sổ sự việc, tinh chỉnh ngưỡng khu vực và **chỉ bật cảnh báo chính thức sau khi có phê duyệt bằng văn bản của Ban giám hiệu**.
