# QUY TRÌNH CHUẨN TRIỂN KHAI PHIÊN BẢN TINH GỌN `SAFECAM-ORIN LITE` (CHẠY MÔ HÌNH TRÊN JETSON ORIN)

> **Tài liệu gốc kế thừa:** Xây dựng trực tiếp từ bộ 4 hồ sơ nền tảng của dự án `SafeCam Dyad-Causal v2.0`:
> - [00_TONG_QUAN_KIEN_TRUC_PHAN_CUNG_VA_LUAN_DIEM_THUYET_PHUC.md](./core/00_TONG_QUAN_KIEN_TRUC_PHAN_CUNG_VA_LUAN_DIEM_THUYET_PHUC.md)
> - [01_KE_HOACH_TONG_THE_CAU_HINH_A_JETSON_ORIN_NANO.md](./core/01_KE_HOACH_TONG_THE_CAU_HINH_A_JETSON_ORIN_NANO.md)
> - [02_KE_HOACH_TONG_THE_CAU_HINH_B_R7000_VA_EDGE_SERVER.md](./core/02_KE_HOACH_TONG_THE_CAU_HINH_B_R7000_VA_EDGE_SERVER.md)
> - [03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md](./core/03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md)
>
> **Mục tiêu tài liệu:** Chuyển hóa kiến trúc đầy đủ `v2.0` thành **một phiên bản đơn giản hơn (`SafeCam-Orin Lite`)** kèm **Quy trình chuẩn 7 bước (`SOP-01` → `SOP-07`)** để đưa mô hình chạy thực tế, nhẹ, ổn định 24/7 trên họ bo mạch **NVIDIA Jetson Orin** (trọng tâm: **`Jetson Orin Nano 8GB Super 25W`**, có bảng mở rộng lên **`Orin NX 16GB`**), đồng thời giữ nguyên đường nâng cấp sạch sẽ về bản `v2.0` đầy đủ mà không phải đập đi viết lại.

**Quy ước minh bạch số liệu (thống nhất với 4 file gốc):**
- **`(Đo thật)`**: Số liệu gốc đã benchmark trực tiếp trên `RTX 4060 Laptop 8GB` từ tài liệu `00` và `02`.
- **`(Mục tiêu / Đề xuất)`**: Ngưỡng khởi đầu cho bản tinh gọn, hiệu chỉnh qua thực nghiệm và `Shadow Mode`.
- **`(Chưa kiểm chứng)`**: Hiệu năng thực tế trên bo mạch Jetson Orin đích — **bắt buộc chốt bằng cổng đo `trtexec` ở Bước 3 (`SOP-03`)**.

---

## 1. Triết lý Tinh gọn: Cắt gì để Nhẹ trên Jetson Orin & Tuyệt đối KHÔNG Cắt gì?

Trên **Jetson Orin Nano 8GB** (`Unified LPDDR5 8 GB` dùng chung OS + GPU + Decode, `25W`, có `NVDEC` nhưng **không có `NVENC` phần cứng**), sai lầm phổ biến nhất là cố nhồi nguyên bản kiến trúc đa nhánh lớn lên bo mạch ngay từ ngày đầu, dẫn tới OOM, nghẽn CPU Arm hoặc phải sửa lỗi cùng lúc nhiều tầng.

**`SafeCam-Orin Lite`** áp dụng nguyên tắc **"Giữ lõi phân biệt Đánh giỡn vs Đánh thật + Giữ kỷ luật phần cứng/pháp lý — Cắt mọi tầng phụ nặng tài nguyên ở Vòng 1"**:

### 1.1. Bảng Đối chiếu Cắt giảm (`v2.0 Đầy đủ` → `SafeCam-Orin Lite`)

| # | Hạng mục | Bản `v2.0` Đầy đủ (File `00`–`03`) | Bản Tinh gọn **`SafeCam-Orin Lite`** | Lý do Kỹ thuật trên Jetson Orin | Khi nào Bật lại? |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Tầng 2B Video 3D** (`VideoMAE-v2-Small` / `MoViNet`) | Chạy song song cùng `DyadGCN-Lite` trên ROI RGB `16×224×224` | **TẮT mặc định** — chỉ chạy thuần **Pose + `DyadGCN-Lite` (`1.64M` params)** | Giải phóng ngay `~550 MB` RAM, bỏ `ActivePairROIBuffer` (`43.3 MB`), cắt `~45–65 ms/cặp` GPU, và **sạch 100% rủi ro bản quyền `CC-BY-NC-4.0`** ngay từ đầu *(phù hợp phương án nhánh đơn ở Mục 4.1 & 7.2 file `03`)*. | Khi Ablation chứng minh nhánh đơn tụt `≥ 2.0%` F1 hoặc báo giả cao ở cảnh che khuất tay chân (dùng `MoViNet Apache-2.0`). |
| **2** | **Quy mô Camera đầu vào** | `3–4 cam @ 10–12 FPS` (A) hoặc `8–10 cam` (B) | Bắt đầu chuẩn hóa từ **`1 → 2 cam @ 12 FPS`**, tối đa **`3 cam @ 12 FPS`** *(chốt tại `SOP-03`)* | Tránh vỡ tải khi mới dựng hệ thống; dễ kiểm soát nhiệt độ SoC `< 75°C` và giữ RAM trống `> 55–60%`. | Tăng lên `3–4 cam` khi `trtexec` đạt dư biên `≥ 30%` GPU; `> 4 cam` chuyển sang `Orin NX 16GB` hoặc `Cấu hình B`. |
| **3** | **Kênh kích hoạt** | 4 kênh: `K` (Động năng), `B` (Ép góc/Vây), `F` (Té ngã + VideoMAE), `W` (Hung khí) | **2 kênh lõi (`K` + `B`)**; `Kênh F` dạng **rule hình học tùy chọn** (`Off-by-Default`); **TẮT `Kênh W`** | Giữ đúng bài toán cốt lõi (bạo lực & bắt nạt học đường); không tốn thêm model detector hung khí hay model xác nhận ngã. | Bật `Kênh F` khi cần theo dõi té ngã y tế; `Kênh W` chỉ chạy trên Cấu hình B (`RTX 4060`). |
| **4** | **Tầng 0 Ngủ đông GPU** | Hạ suy luận `1 FPS ↔ 12 FPS` khi hành lang vắng | **Tùy chọn bật ở Vòng 2** *(mặc định chạy đều `10–12 FPS` với `1–2 cam`; bật lại khi chạy `3 cam` 24/7)* | Giảm độ phức tạp trạng thái khi debug; khi đã bỏ Tầng 2B, tải GPU Pose `672×384` nhẹ hơn nhiều. **Vẫn giữ nguyên `NVDEC` giải mã liên tục sạch `DPB`.** | Bật khi triển khai cố định `3 cam` 24/7 cần giảm điện & nhiệt độ trong hộp kín. |
| **5** | **Hiệu chuẩn Hình học** | `Homography 4 điểm + Kalman` (sàn phẳng) + `Torso-Scale` (cầu thang/lớp đông) | **Mặc định dùng `Torso-Scale`** toàn cục lúc dựng Lab; bổ sung **`Homography 4 điểm + Kalman` (`≤ 12 m`)** ở bước lắp cố định hành lang phẳng | Cho phép chạy ngay trên mọi video/góc camera mà không phải chấm gạch ngay từ Bước 1; tuyệt đối không áp Homography lên cầu thang 3D. | Bật `Homography + Kalman` cho các camera hành lang phẳng dài `6–12 m` khi chạy `Shadow Mode`. |
| **6** | **Xuất Bằng chứng & Nén MP4** | Fast-Path Keyframes + Worker nền nén MP4 6s (`720p@10fps libx264`) | **Chuẩn Fast-Path: JSON + `3 Keyframes` (Trước/Đỉnh/Sau) đã mờ mặt kép `< 150 KB`**. **Tắt nén MP4 `libx264` mặc định** | Jetson Orin Nano **không có `NVENC`**; tránh chiếm CPU Arm mã hóa video gây giật tracker. Đủ bằng chứng cho giám thị xác minh trong `≤ 3.0 s`. | Bật worker `libx264 ultrafast` (`nice -n 15`, khóa tối đa `2 nhân Arm`) chỉ khi nhà trường bắt buộc cần clip MP4. |
| **7** | **Phân mức Cảnh báo & Học lại** | 3 mức (`RED` / `YELLOW_REVIEW` SLA 24h / `NORMAL`) + Vòng học lại Cấp 2 (LoRA + Anchor + Golden + Shadow 7d) | **2 luồng gọn:** `RED_CONFIRMED` (đẩy Push LAN) + `YELLOW_LOG` (lưu sổ nhật ký không còi, trần `10–15 mục/ngày`). **Chỉ hiệu chuẩn Cấp 1 (chỉnh ngưỡng theo khu vực)** | Tránh quá tải vận hành và loại bỏ hoàn toàn rủi ro "tự đầu độc" mô hình khi chưa có đủ dữ liệu nhãn sạch. | Kích hoạt `YELLOW_REVIEW` SLA & Học lại Cấp 2 sau khi tích lũy đủ dữ liệu từ giai đoạn Pilot. |
| **8** | **Bảo mật & Triển khai Cụm** | `mTLS`, `LUKS`, `SQLCipher`, `MFA`, `RBAC`, `Signed OTA`, `SBOM`, `Multi-Cam Correlation` | Chạy **1 hộp đơn lẻ nội bộ (LAN-only, không mở Internet)**, `TLS 1.3`, `SQLCipher AES-256` (Queue `≥ 24h`), `Cache-Control: no-store`, `Audit Log`, `Auto-Purge 14–30 ngày` | Đạt chuẩn bảo vệ dữ liệu tối thiểu của `Luật 91/2025/QH15` mà không làm chậm tiến độ dựng bản chạy đầu tiên. | Bổ sung `mTLS`, `LUKS` toàn ổ, `Signed OTA`, `SBOM` và Dashboard đa cụm khi đóng gói thương mại. |

### 1.2. 7 Quy tắc Sống còn **TUYỆT ĐỐI KHÔNG CẮT BỎ** (Kế thừa trực tiếp từ File `01` & `03`)

1. **Lưu trữ & Công suất:** Cài OS/App/DB trên **`SSD M.2 NVMe`** (cấm thẻ `microSD`), tắt giao diện đồ họa (`multi-user.target`), khóa chế độ **`25W`** khi chạy bền 24/7.
2. **An toàn luồng RTSP & Decoder:** Qua **`MediaMTX` (đúng 1 kết nối RTSP/cam)**, tắt `Smart Codec`, khóa `GOP = 1–2s`, dùng **`nvv4l2decoder` (`NVDEC`) giải mã liên tục** giữ sạch `DPB 100%`.
3. **Đầu vào 16:9 & Chống tráo ID:** Khung **`672×384`** không viền đen + **`DyadTube(min_id, max_id)`** + **`S_prio` Top-8 cặp**.
4. **Lõi lọc Đánh giỡn:** Giữ trọn **`DyadGCN-Lite`** (cửa sổ trượt `3.0–3.2 s`, `stride = 0.5 s`) + **`Co-Walking Veto`** hậu va chạm `1.5 s` để chốt `RED` trong `2.5–3.0 s`.
5. **Quyền riêng tư & Pháp lý 2026:** **Mờ mặt kép `≥ 95%` (`YuNet MIT` ∪ `Elip Đầu–Vai +35% Pose`)** trước khi lưu/gửi; tắt thu âm; không nhận diện khuôn mặt; xử lý `100% On-Premise`; hoàn tất rà soát **`Luật 91/2025/QH15` + `QĐ 33/2026/QĐ-TTg`** trước khi lắp chạy thử tại trường.
6. **Chống "Chết ngầm" & Mất điện:** Gắn **`Pin RTC` + `NTP ≤ 100 ms`**, có **`Heartbeat 30s`**, **`Tamper Detection ≤ 60s`**, `systemd Watchdog`, và khi ra hiện trường bắt buộc dùng **`UPS 1000VA` đồng bộ 3 mắt xích**.
7. **Kỷ luật Cổng Nghiệm thu:** Phải vượt **`trtexec` (Gate 1)** trước khi chốt số cam và chạy đủ **`Shadow Mode` 14 ngày học tắt còi (Gate 3)** trước khi bật còi thật.

---

## 2. Kiến trúc & Ngân sách Bộ nhớ Bản Tinh gọn `SafeCam-Orin Lite`

### 2.1. Sơ đồ Đường ống Thực thi trên Jetson Orin

```mermaid
flowchart TD
    A["Camera IP (1-3 Cam)\n1080p @ 12fps, H.264, GOP 1-2s, NTP"] --> B["MediaMTX Proxy (arm64)\nĐúng 1 phiên RTSP/cam"]
    B --> C["GStreamer nvv4l2decoder (NVDEC)\nGiải mã liên tục sạch DPB 100% + VIC Resize 672x384"]
    C --> T["Tamper & Health Monitor\nSo ảnh nền <=60s | Heartbeat 30s"]
    C --> KBUF["KeyframeRingBuffer (RAM nhỏ)\nGiữ 1 ảnh/0.5s trong 6s gần nhất"]
    C --> D["Tầng 1: Pose 672x384 TensorRT FP16\nYOLO26s-pose (R&D) / RTMO-s Apache-2.0 (Thương mại)"]
    D --> E["ByteTrack + DyadTube(min_id, max_id)\nHình học Torso-Scale (hoặc Homography <=12m)\nLọc ưu tiên S_prio -> Top-8 Cặp"]
    E --> SBUF["SkeletonRingBuffer (3.2s tiền + hiện tại)\n< 2 MB RAM - Chuẩn hóa theo thời gian thực"]
    E --> F{"2 Kênh Kích hoạt Lõi\n(+ Kênh F Rule Tùy chọn)"}
    F -->|"Kênh K: Động năng cao"| G["Tầng 2A: DyadGCN-Lite (1.64M)\nTensorRT FP16 (~9-12 ms/cặp dự kiến)\nCửa sổ trượt 3.0-3.2s, stride 0.5s"]
    F -->|"Kênh B: Ép góc >=3s / Vây >=3"| G
    G --> H["Tầng 3: Kiểm chứng Hậu Va chạm (1.5s)\nCo-Walking Veto & Xác nhận 2 cửa sổ"]
    H -->|"Đi song song / Đổi vai"| I["PLAY_VETOED\nĐóng ca êm, 0 báo giả"]
    H -->|"Mơ hồ / Điểm cao 1 lần"| J["YELLOW_LOG\nGhi nhật ký không còi (max 10-15/ngày)"]
    H -->|"Xô xát / Bắt nạt 2 cửa sổ"| K["RED_CONFIRMED (2.5-3.0s)\nLấy 3 Keyframes từ KBUF"]
    K --> L["Worker Nền Nhẹ (nice -n 15, 1-2 nhân Arm)\nMờ mặt kép YuNet (MIT) U Pose >=95%"]
    L --> M["Fast-Path Push LAN (TLS 1.3, <150 KB)\n+ Hàng đợi SQLCipher AES-256 >=24h\n+ Auto-Purge 14-30 ngày"]
```

### 2.2. Ngân sách Bộ nhớ Hợp nhất `8.0 GB` (So sánh với Bản Đầy đủ)

| Thành phần trong `SafeCam-Orin Lite` | Chế độ Chạy | Dự toán RAM Hợp nhất | So với Bản A Đầy đủ (`01`) |
| :--- | :--- | :---: | :--- |
| **JetPack 6.x Headless** (`multi-user.target`, tắt GNOME) | Thường trực | `~850 MB` | Giữ nguyên |
| **CUDA + cuDNN + TensorRT Runtime Context** | Thường trực | `~550 MB` | Giảm `~100 MB` (bỏ engine VideoMAE) |
| **`MediaMTX` + `nvv4l2decoder` (`3 luồng 1080p`)** | Thường trực | `~300 MB` | Giảm `~120 MB` (bỏ `H264PacketRingBuffer` 16s nếu chưa xuất MP4) |
| **Tầng 1: `YOLO26s-pose` / `RTMO-s` (`672×384`, Batch `1–3`)** | TensorRT FP16 | `~260 MB` | Giữ nguyên |
| **Tầng 2A: `DyadGCN-Lite` (`1.64M` params)** | TensorRT FP16 | `~75 MB` | Giữ nguyên |
| **Tầng 2B: `VideoMAE-v2-Small` / `MoViNet`** | **Đã tắt ở bản Lite** | **`0 MB`** | **Tiết kiệm `~550 MB`** |
| **Tracker + `SkeletonRingBuffer` + `KeyframeRingBuffer` (Top-8)** | Thường trực | `~250 MB` | **Tiết kiệm `~250 MB`** (bỏ `ActivePairROIBuffer` 43.3 MB + 12 slot dày) |
| **FastAPI (TLS 1.3) + `SQLCipher AES-256` Queue + `Tamper/Heartbeat`** | Thường trực | `~180 MB` | Gọn nhẹ |
| **Worker Nền: `YuNet (MIT)` Mờ mặt Kép + Nén 3 ảnh JPEG** | Async (`nice -n 15`, 1–2 threads) | `~150 MB` | **Tiết kiệm `~100 MB`** (bỏ `libx264` MP4 mặc định) |
| **TỔNG ĐỈNH TẢI BẢN `SAFECAM-ORIN LITE` (3 CAM THỨC 100%)** | **0 lần nạp/xả model** | **`~2,615 MB` (`~2.55 GiB`)** | **Giảm `~1.16 GB` so với bản A đầy đủ (`~3.78 GB`)** |
| **VÙNG ĐỆM AN TOÀN TRÊN `ORIN NANO 8GB`** | Chống OOM 24/7 | **`~5,577 MB` (`> 5.4 GiB`, dư `> 68%`)** | **Ngưỡng đạt Gate Lab: `< 4.0 GB` (dư `> 50%`)** |

### 2.3. Quy hoạch Nhanh theo Dòng Bo mạch Jetson Orin

| Dòng Bo mạch | Bộ nhớ & Bộ mã hóa | Cấu hình `SafeCam-Orin Lite` Khuyến nghị | Khả năng Mở rộng sau Bước 7 |
| :--- | :--- | :--- | :--- |
| **`Jetson Orin Nano 8GB Super` (`25W`)** *(Trọng tâm)* | `8 GB` Unified, có `NVDEC`, **không `NVENC`** | **`2 cam @ 12 FPS`** (khởi đầu) → **`3 cam @ 12 FPS`** *(sau `trtexec`)*; Fast-Path 3 ảnh mờ mặt | Bật thêm `Async MP4 libx264` (2 nhân CPU) hoặc Tầng 2B nếu còn dư `> 30%` GPU/RAM. |
| **`Jetson Orin NX 16GB` (`25W` / `reComputer J4012`)** | `16 GB` Unified, có **`NVDEC + NVENC`** | **`4–6 cam @ 12 FPS`** cùng quy trình `SafeCam-Orin Lite` | Bật mượt **`h264_nvenc` MP4 1080p** + Tầng 2B (`MoViNet Apache-2.0`) cho `6 cam`. |

---

## 3. Quy trình Chuẩn 7 Bước Chạy Mô hình trên Jetson Orin (`SOP-01` → `SOP-07`)

> **Nguyên tắc phân công phần cứng bắt buộc:** Mọi công việc **huấn luyện, kiểm thử độ chính xác offline (`Ablation`), và xuất `.onnx`** đều thực hiện trên **máy trạm GPU sẵn có (`Lenovo Legion R7000 RTX 4060`)**. **Jetson Orin** chỉ dùng để **biên dịch `.engine` TensorRT, đo chuẩn `trtexec`, tích hợp pipeline và chạy suy luận 24/7**.

---

### BƯỚC 1 (`SOP-01`): Chuẩn hóa Hệ điều hành JetPack 6 Headless & Phần cứng trên NVMe

**Mục tiêu:** Đưa bo mạch Jetson Orin về trạng thái sạch, nhẹ RAM nhất, không nghẽn lưu trữ và giữ đúng đồng hồ thời gian.

**Thao tác chuẩn:**
1. **Lắp phần cứng nền bắt buộc:** Gắn ổ **`SSD M.2 NVMe ≥ 256 GB`** và **Pin RTC** lên bo mạch trước khi flash *(tuyệt đối không vận hành dự án trên thẻ `microSD`)*.
2. **Flash JetPack 6.x (`L4T R36.x`) trực tiếp lên NVMe** qua SDK Manager / `initrd flash` (bao gồm `CUDA`, `cuDNN`, `TensorRT`, `GStreamer NVIDIA plugins`, `DeepStream` nếu dùng pipeline C++/Python GStreamer).
3. **Tắt hoàn toàn giao diện đồ họa (Headless) & dịch vụ thừa:**
   ```bash
   sudo systemctl set-default multi-user.target
   sudo systemctl disable --now gdm3 bluetooth cups 2>/dev/null || true
   sudo reboot
   ```
4. **Khóa chế độ công suất `25W` cho chạy bền 24/7:**
   *(Lưu ý: ID chế độ `nvpmodel` thay đổi giữa JetPack 6.0/6.1 và JetPack 6.2 Super — luôn kiểm tra bảng mode trước khi đặt, tuyệt đối không khóa `MAXN SUPER` cho chạy 24/7 để tránh thermal throttling.)*
   ```bash
   # Xem danh sách chế độ công suất hiện có trên bo mạch
   grep -E "POWER_MODEL" /etc/nvpmodel.conf
   sudo nvpmodel -q --verbose

   # Chọn đúng ID của chế độ 25W (thay <ID_25W> theo file cấu hình thực tế)
   sudo nvpmodel -m <ID_25W>
   ```
5. **Đồng bộ thời gian `NTP ≤ 100 ms` & Kiểm tra ổ NVMe:**
   ```bash
   sudo apt-get update && sudo apt-get install -y chrony v4l-utils ffmpeg
   sudo systemctl enable --now chrony
   chronyc tracking
   lsblk -o NAME,MOUNTPOINT,SIZE,MODEL
   ```
6. **Tạo phân vùng/thư mục dữ liệu riêng cho SafeCam** trên SSD NVMe (`/opt/safecam/` cho mã nguồn & engine, `/var/lib/safecam/` cho SQLCipher DB & ảnh sự vụ có giới hạn dung lượng).

**Tiêu chí đạt Bước 1:**
- `free -h` sau khi khởi động lại dùng **`< 1.0 GB` RAM**.
- Phân vùng `/` và `/var/lib/safecam` nằm trên `/dev/nvme0n1*`.
- `nvpmodel -q` báo đúng mode **`25W`**; `chronyc tracking` lệch **`< 100 ms`**; `timedatectl` xác nhận RTC hoạt động.

---

### BƯỚC 2 (`SOP-02`): Chuẩn bị, Huấn luyện & Xuất 3 Mô hình Sạch sang ONNX (Trên Máy trạm `R7000`)

**Mục tiêu:** Đóng gói đúng **3 tệp `.onnx` gọn nhẹ** tương thích TensorRT 10.x trên Jetson Orin, không kéo theo trọng số phi thương mại khó gỡ khi thương mại hóa.

**Danh mục 3 mô hình lõi của `SafeCam-Orin Lite`:**

| Khối | Bản R&D / Lab nhanh | Bản Thương mại Sạch 100% | Định dạng Đầu vào / Đầu ra Chuẩn |
| :--- | :--- | :--- | :--- |
| **1. Tầng 1 — Pose 16:9** | `YOLO26s-pose` (`AGPL-3.0`) | **`RTMO-s`** (`Apache-2.0`, 17 khớp COCO) | Input: `[B, 3, 384, 672]` (`FP32` ONNX → biên dịch `FP16`)<br>Output: BBox + 17 khớp `(x, y, conf)` |
| **2. Tầng 2A — Phân loại Cặp** | **`DyadGCN-Lite`** (`1.64M` params) | **`DyadGCN-Lite`** (train 100% trên **Dataset Nhóm A**) | Input: `[B, C, T, 17, 2]` (chuẩn hóa `T=36` hoặc `T=48` cho cửa sổ `3.2 s`)<br>Output: Logits `[normal_play, fight_bullying]` |
| **3. Mờ mặt Kép** | **`YuNet`** (`OpenCV Zoo — MIT`) | **`YuNet`** (`OpenCV Zoo — MIT` cả code & weights) | Input: ảnh keyframe đã cắt/resize (OpenCV `FaceDetectorYN`, conf `≥ 0.15`) |

**Thao tác chuẩn (thực hiện trên PC/Laptop `RTX 4060`):**
1. **Chuẩn bị dữ liệu sạch theo Bắt buộc #3 (file `03`):**
   - Tách tập nghiêm ngặt theo **nhóm người + hành lang + buổi quay (`Actor & Corridor Disjoint`)**, chạy kiểm tra tự động **`pHash / dHash`** xác nhận **`0% Data Leakage`**.
   - Áp dụng **`Temporal Speed Warping (1.15× – 1.45×)`** lên pha vung tay clip tự diễn; tuân thủ tuyệt đối **`Zero-Injury Rule`** (nệm bảo hộ `≥ 10–15 cm`, không dùng trẻ em diễn).
   - Phân tách rõ **Dataset Nhóm A** (tự quay có đồng thuận, `CAUCAFall`, `GMDCSA-24`) để sẵn sàng train lại bản thương mại khi loại bỏ Nhóm B (`RWF-2000`, `SCVD`, `RLVS`, `UBI-Fights`, `AIRTLab`, `URFall`, `Le2i`).
2. **Xuất `pose_672x384.onnx`:**
   - Chọn `opset=17`, bật `onnxsim` (`simplify=True`), giữ **Dynamic Batch** ở chiều `0` (`batch = 1..3`, cố định chiều không gian `H=384, W=672`) để TensorRT tối ưu tốt nhất.
   - Kiểm tra tên tensor input/output rõ ràng (`images`, `output0`).
3. **Huấn luyện & xuất `dyadgcn_lite.onnx`:**
   - Chuẩn hóa tọa độ khung xương theo tâm hông & chiều cao thân (`torso_h`) để bất biến với cự ly và độ phân giải.
   - Đảm bảo cửa sổ đầu vào được **nội suy theo thời gian thực `3.0–3.2 s`** (bất kể luồng vào `10 FPS` hay `12 FPS` đều nội suy đều về đúng `T` khung của model).
   - Xuất ONNX `opset=17`, kiểm tra sai số giữa PyTorch và ONNX Runtime (`max_abs_diff < 1e-4`).
4. **Đóng gói 3 tệp `.onnx` kèm `SHA-256` & `Model Card`** chuyển sang `/opt/safecam/models/onnx/` trên Jetson Orin.

**Tiêu chí đạt Bước 2:**
- 3 tệp `.onnx` vượt kiểm tra `onnx.checker.check_model()` và khớp đầu ra với bản PyTorch.
- Có báo cáo đánh giá trên `Locked Test` (`0%` rò rỉ dữ liệu) và danh sách giấy phép dữ liệu/trọng số rõ ràng.

---

### BƯỚC 3 (`SOP-03`): Biên dịch TensorRT FP16 & Cổng Đo Chuẩn `trtexec` Bắt buộc trên Jetson Orin *(GATE 1)*

**Mục tiêu:** Biên dịch `.engine` trực tiếp trên GPU Ampere (`SM 8.7`) của chính bo mạch đích và **chốt cứng bằng số đo thật** số camera chạy được mà không vỡ tải giờ ra chơi.

> **Cảnh báo bắt buộc:** Không bao giờ copy file `.engine` biên dịch từ `RTX 4060` (hoặc từ phiên bản JetPack khác) sang Jetson Orin — tệp `.engine` phải được biên dịch ngay trên chính thiết bị chạy.

**Thao tác chuẩn trên Jetson Orin:**
1. **Mở 1 terminal giám sát nhiệt & RAM thời gian thực bằng `tegrastats`:**
   ```bash
   sudo tegrastats --interval 1000 --logfile /tmp/tegrastats_bench.log &
   ```
2. **Biên dịch & Đo `pose_672x384_fp16.engine` (Dynamic Batch `1..3`):**
   ```bash
   /usr/src/tensorrt/bin/trtexec \
     --onnx=/opt/safecam/models/onnx/pose_672x384.onnx \
     --saveEngine=/opt/safecam/models/trt/pose_672x384_fp16.engine \
     --fp16 \
     --minShapes=images:1x3x384x672 \
     --optShapes=images:2x3x384x672 \
     --maxShapes=images:3x3x384x672 \
     --memPoolSize=workspace:1024MiB
   ```
   Sau đó đo riêng thông lượng ở từng cỡ lô (`batch = 1, 2, 3`):
   ```bash
   for B in 1 2 3; do
     echo "=== BENCH POSE BATCH=${B} ==="
     /usr/src/tensorrt/bin/trtexec \
       --loadEngine=/opt/safecam/models/trt/pose_672x384_fp16.engine \
       --shapes=images:${B}x3x384x672 \
       --warmUp=2000 --duration=15 --useCudaGraph --noDataTransfers=false
   done
   ```
3. **Biên dịch & Đo `dyadgcn_lite_fp16.engine`:**
   ```bash
   /usr/src/tensorrt/bin/trtexec \
     --onnx=/opt/safecam/models/onnx/dyadgcn_lite.onnx \
     --saveEngine=/opt/safecam/models/trt/dyadgcn_lite_fp16.engine \
     --fp16 \
     --memPoolSize=workspace:256MiB \
     --warmUp=1000 --duration=10
   ```
4. **Kiểm tra độ lệch số học `ONNX (FP32)` vs `TensorRT (FP16)`:** Chạy 100 khung/mẫu thật qua cả hai phiên bản, xác nhận sai lệch tọa độ Pose `< 1–2 px` và sai lệch xác suất `DyadGCN-Lite` `< 0.01` *(chỉ xét lượng tử hóa INT8 cho Pose khi cần thêm tốc độ và phải chứng minh Recall giảm `≤ 1–2 điểm %`)*.
5. **Áp công thức Ngân sách GPU Giờ Cao điểm để Chốt cứng Số Camera:**
   Gọi $L_{\text{pose}}(B)$ là độ trễ `p95` (ms) của Pose ở lô $B$ camera, $L_{\text{gcn}}$ là độ trễ `p95` (ms) của `DyadGCN-Lite`, giả định đỉnh giờ ra chơi có tối đa $N_{\text{pair}} = 6$ cặp kích hoạt thẩm định trong cùng 1 giây:

   $$T_{\text{GPU\_1s}} = F \times L_{\text{pose}}(B) + N_{\text{pair}} \times L_{\text{gcn}} \le 700\text{ ms/giây}$$

   *(Giữ tối thiểu `30%` biên an toàn GPU cho tiền/hậu xử lý và chống rớt khung.)*

**Bảng Ra quyết định Chốt Cổng `GATE 1` (`TC-12` Tinh gọn):**

| Kết quả đo thật `trtexec` ở `25W` (`Chưa kiểm chứng → Điền số thật`) | Quyết định Chốt Cấu hình Chạy |
| :--- | :--- |
| $B=3,\ F=12\text{ FPS}$ có $T_{\text{GPU\_1s}} \le 700\text{ ms}$, RAM `< 3.5 GB`, nhiệt `< 75°C` | **Chốt `3 Camera @ 12 FPS`** |
| $B=3,\ F=12\text{ FPS}$ vượt `700 ms`, nhưng $B=3,\ F=10\text{ FPS}$ hoặc $B=2,\ F=12\text{ FPS}$ đạt `≤ 700 ms` | **Chốt `3 Camera @ 10 FPS`** *(hoặc ưu tiên mượt **`2 Camera @ 12 FPS`**)* |
| $B=2,\ F=10\text{ FPS}$ vẫn vượt `700 ms` hoặc bị thermal throttling | Kiểm tra lại tản nhiệt/mode `25W`; chuyển sang model Pose nhẹ hơn (`RTMO-t` / `YOLO26n-pose`) và đo lại |

---

### BƯỚC 4 (`SOP-04`): Dựng Hạ tầng Luồng Video `MediaMTX` + `NVDEC` (Giữ sạch `DPB`)

**Mục tiêu:** Tách rời nguồn camera thật khỏi lõi AI để không bao giờ làm treo đầu ghi NVR cũ và loại bỏ triệt để bệnh vỡ nhòe hình GOP.

**Thao tác chuẩn:**
1. **Chuẩn hóa thông số trên từng Camera IP (Bắt buộc #1, file `03`):**
   - Codec: `H.264 Main/High Profile` — **TẮT `Smart Codec` (`H.264+` / `H.265+`)**.
   - Độ phân giải & FPS: `1080p` (`1920×1080`), khóa cứng **`12 FPS`** (hoặc `10 FPS` theo Bước 3), tắt `Auto FPS`.
   - Khung khóa: **`GOP / I-frame interval = 12 – 24` (`1 – 2 giây`)**.
   - Hình ảnh & Giờ: Bật **`WDR`** chống ngược sáng; đồng bộ **`NTP`** với mạng nội bộ.
2. **Cài đặt `MediaMTX` (`linux_arm64`) làm trạm trung chuyển duy nhất:**
   - Khai báo đúng **1 nguồn RTSP (`sourceOnDemand: no`)** cho mỗi camera để `MediaMTX` chỉ giữ đúng 1 kết nối tới camera/NVR gốc, phân phối lại qua `rtsp://127.0.0.1:8554/cam1..cam3` trong mạng loopback (độ trễ `< 5 ms`, không tốn băng thông mạng LAN).
3. **Dựng Bộ giải mã GStreamer dùng phần cứng `NVDEC` + `VIC`:**
   - Sử dụng chuỗi phần cứng Jetson (`rtspsrc protocols=tcp latency=150 ! rtph264depay ! h264parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx,width=672,height=384 ! appsink drop=true max-buffers=2`) để:
     - Giải mã bằng chip **`NVDEC`** (`0%` CUDA, `< 2.5W`), **giải mã liên tục 100% khung** để giữ sạch bộ đệm tham chiếu `DPB` (tuyệt đối không bật/tắt `AVDISCARD_NONKEY`).
     - Resize từ `1080p` → `672×384` bằng phần cứng **`VIC` (`nvvidconv`)** thay vì dùng `cv2.resize` trên CPU Arm.
     - Kênh lưu `KeyframeRingBuffer` lấy ảnh gốc `720p/1080p` theo nhịp thưa (`2 FPS`, giữ `6 s` = tối đa `12 ảnh/cam`, nén JPEG hoặc giữ nhẹ trong RAM `< 25 MB/cam`) để phục vụ Fast-Path khi có sự kiện.
4. **Cài cơ chế tự nối lại (`Auto-Reconnect`):** Nếu mất tín hiệu RTSP quá `5–10 s`, tự khởi động lại nhánh nguồn camera đó độc lập mà **không làm sập các camera còn lại**.

**Tiêu chí đạt Bước 4:**
- Chạy liên tục 30 phút với `2–3` luồng RTSP thật (hoặc luồng lặp qua `MediaMTX`): `0%` vỡ hình xanh/nhòe, tải CPU Arm `< 35%`, rút dây mạng 1 camera 15 giây rồi cắm lại tự nối trong `≤ 15 s` không ảnh hưởng camera khác.

---

### BƯỚC 5 (`SOP-05`): Tích hợp Lõi Suy luận `SafeCam-Orin Lite` theo 3 Nấc Tăng dần

Thực hiện đúng trình tự 3 nấc — **xong và đo ổn định từng nấc mới sang nấc tiếp theo**:

#### Nấc 5.1 — Tầng 1 (`Pose 672×384` + `ByteTrack` + `DyadTube` + `S_prio Top-8`)
1. Đưa lô khung hình `672×384` (tối đa `batch = số cam chốt ở Bước 3`) vào `pose_672x384_fp16.engine`.
2. Áp dụng **`Exclusion Mask`** (đa giác loại trừ cửa kính phản chiếu, đường xe ngoài cổng, màn hình TV).
3. Chạy `ByteTrack` gán ID; gom mọi cặp người đứng gần trong bán kính chuẩn hóa bằng **`DyadTube(min_id, max_id)`** (miễn nhiễm tráo ID khi mặc đồng phục giống nhau).
4. **Hình học thích ứng gọn nhẹ:**
   - Giai đoạn Lab & khu vực cầu thang 3D: dùng **`Torso-Scale`** (đo khoảng cách & vận tốc theo bội số chiều cao thân `torso_h`).
   - Khi lắp cố định hành lang phẳng `≤ 12 m`: bật tùy chọn **`Homography 4 điểm gạch lát nền + Kalman Filter + Jump-Clamp`** (`ground_y = max(ankle_y, hip_y + k * torso_h)`).
5. **Chấm điểm ưu tiên cặp `S_prio` (`< 0.05 ms` CPU):** Loại ngay cặp đi bộ đều cùng tốc độ; giữ tối đa **`Top-8` cặp** có dấu hiệu động năng cao hoặc áp sát bất thường vào **`SkeletonRingBuffer`** (lưu lịch sử `3.2 s` khớp xương, tốn `< 2 MB` RAM).
6. **2 Kênh Kích hoạt Lõi:**
   - **Kênh K (Xung đột động năng):** Khoảng cách giữa 2 thân nhỏ hơn ngưỡng + vận tốc khớp cổ tay/khuỷu hướng về đối phương tăng đột biến.
   - **Kênh B (Bắt nạt ít chuyển động):** Áp sát bất thường `< 0.45 × torso_h` duy trì **`≥ 3.0 giây`** (ép tường/túm áo) hoặc **`≥ 3` người bao vây** cùng 1 tâm trong **`≥ 3.0 giây`**.
   - *(Tùy chọn)* **Kênh F (Té ngã đơn giản):** Tắt mặc định; nếu bật, chỉ dùng rule sụt chiều cao hông/vai đột ngột + tỷ lệ khung nằm ngang duy trì `≥ 1.5 s`.

#### Nấc 5.2 — Tầng 2A (`DyadGCN-Lite`) + Tầng 3 (`Co-Walking Veto` & Chốt 2 Cửa sổ)
1. Khi Kênh K hoặc Kênh B của một `DyadTube` kích hoạt (mốc `t = 0`), trích xuất cửa sổ trượt **`3.0 – 3.2 giây`** từ `SkeletonRingBuffer` (đã có sẵn `1.5 s` tiền sự kiện), chuẩn hóa về đúng `T` khung và chạy **`dyadgcn_lite_fp16.engine`** theo bước trượt **`stride = 0.5 s`**.
2. Thực thi **Máy trạng thái Nhân quả Hậu Va chạm (Tầng 3):**
   - Tại **`t + 1.0 s`** (Cửa sổ 1: `1.5 s` trước + `1.0 s` va chạm): Nếu xác suất vượt ngưỡng → chuyển nội bộ sang **`YELLOW_WATCH`** (chưa phát còi).
   - Trong đoạn **`[t + 1.0 s .. t + 2.5 s]`** (Cửa sổ 2 chồng lấp + quan sát quỹ đạo `1.5 s` hậu va chạm):
     - **Nhánh 1 — `PLAY_VETOED` (Đóng ca êm):** Hai em đi song song cùng hướng ($\cos(\vec{v}_1, \vec{v}_2) > 0.70$) hoặc đổi vai rượt đuổi đối xứng rồi tự tách → **Đóng ca, 0 báo giả**.
     - **Nhánh 2 — `RED_CONFIRMED` (Chốt ở `2.5–2.8 s`):** Điểm `DyadGCN-Lite` vượt ngưỡng qua **2 cửa sổ chồng lấp** VÀ có dấu hiệu bất đối xứng / co thủ / bị dồn góc / bị vây kín → Kích hoạt ngay Fast-Path!
     - **Nhánh 3 — `YELLOW_LOG` (Không còi):** Chỉ đạt điểm cao 1 lần hoặc vùng lấp lửng → Ghi nhật ký kiểm tra cuối ngày (khóa trần **`10–15 mục/ngày/cụm`**).

#### Nấc 5.3 — Fast-Path Ẩn danh (`YuNet MIT ∪ Pose`), Hàng đợi Offline & Tự Giám sát
1. **Worker Mờ mặt Kép bất đồng bộ (`nice -n 15`, giới hạn 1–2 nhân CPU):**
   - Rút **3 ảnh keyframes** (`t - 0.5 s`, `t + 1.0 s`, `t + 2.5 s`) từ `KeyframeRingBuffer`.
   - Chạy hợp nhất **Bộ Mờ mặt Kép**: `YuNet (OpenCV Zoo — MIT, conf ≥ 0.15)` **∪** `Elip Đầu–Vai mở rộng +35% từ 17 khớp Pose` → áp làm mờ Gaussian/Pixelate mạnh không thể khôi phục trước khi ghi ổ đĩa hoặc gửi mạng.
2. **Đẩy Fast-Path LAN (`≤ 3.0 s`, `< 150 KB`):**
   - Gửi gói **JSON lược đồ chuẩn `2.0`** (theo Mục 2 file `01`) + 3 ảnh mờ mặt qua kết nối **`TLS 1.3`** nội bộ (header `Cache-Control: no-store`, nhãn trung lập ***"Cần giáo viên xác minh tại [Vị trí]"***) tới WebApp PWA / Bot nội bộ của giám thị.
   - Nếu mất mạng LAN: tự ghi hàng đợi **`SQLCipher AES-256`** cục bộ (đủ chứa **`≥ 24 giờ`**) và tự gửi bù đúng thứ tự thời gian khi có mạng lại.
3. **Tự hủy & Truy vết:** Cron/dịch vụ **`Auto-Purge`** tự xóa vĩnh viễn ảnh & bản ghi quá hạn **`14 – 30 ngày`**; ghi **`Audit Log`** bất biến mọi lượt truy cập/xem/đổi cấu hình.
4. **Giám sát "Còn sống" & Chống phá hoại:**
   - **`Heartbeat` mỗi `30 s`** gửi JSON tình trạng (nhiệt SoC, RAM, dung lượng SSD, FPS từng cam) → quá **`2 phút`** không nhận tín hiệu báo quản trị.
   - **`Tamper Detection`** đối chiếu ảnh nền gốc (`ORB / Histogram`) mỗi `5–10 s` → phát hiện che ống kính, xoay lệch cam `≥ 15°` hoặc mất RTSP trong **`≤ 60 s`** (gửi kênh cảnh báo kỹ thuật riêng).
5. **Đóng gói dịch vụ `systemd` + Watchdog:** Bật `Restart=always`, `RestartSec=5`, `WatchdogSec=30` cho cả `mediamtx.service` và `safecam-lite.service` để tự phục hồi trong `≤ 60 s`.

---

### BƯỚC 6 (`SOP-06`): Kiểm thử & Nghiệm thu Phòng Lab *(GATE 2 — 8 Bài Test Rút gọn)*

Ánh xạ trực tiếp từ 12 cổng `TC-01`–`TC-12` của file `03`, giữ nguyên độ chặt chẽ kỹ thuật cho phạm vi `SafeCam-Orin Lite`:

| Mã Test | Ánh xạ File `03` | Kịch bản Thực thi Chuẩn trên Jetson Orin | Ngưỡng Đạt Bắt buộc (`Pass Criteria`) |
| :-: | :-: | :--- | :--- |
| **`LT-01`** | `TC-12` + `TC-01` | Chạy tải đỉnh 100% đúng số cam chốt ở Bước 3 (`2–3 cam @ 10–12 FPS`) bằng video giờ ra chơi đông người qua `MediaMTX` | Giữ đúng FPS cam kết; `0%` vỡ hình `DPB`; tổng RAM **`< 4.0 GB`** (dư `> 50%`); nhiệt SoC **`< 80°C`** |
| **`LT-02`** | `TC-02` | Bơm 100 sự kiện mô phỏng, đo thời gian từ khung bắt đầu va chạm (`t = 0`) tới khi thiết bị nhận qua LAN hiển thị JSON + 3 ảnh mờ mặt | Độ trễ Fast-Path **`p95 ≤ 3.0 giây`**; gói gửi `< 150 KB` |
| **`LT-03`** | `TC-03` | Soak Test chạy liên tục **`24 giờ`** (kiểm tra sơ bộ) và **`72 giờ`** (chốt bàn giao pilot) với kịch bản lặp giờ học – giờ ra chơi | Rò rỉ RAM **`≤ 2%`**; suy giảm FPS **`≤ 5%`**; nhiệt SoC **`< 80°C`**; **`0` lần crash** |
| **`LT-04`** | `TC-04` + `TC-05` | Ngắt mạng LAN `24 giờ` khi đang tạo sự kiện rồi nối lại; rút điện lưới test **`UPS 1000VA` đồng bộ 3 mắt xích** (`Jetson + Switch PoE + Router`) và test `kill -9` tiến trình | UPS nuôi đồng bộ 3 mắt xích **`≥ 30 phút`**; tự phục hồi **`≤ 60 s`**; gửi bù sự kiện mất mạng **`≥ 99%`** đúng thứ tự |
| **`LT-05`** | `TC-06` | Rút dây mạng hộp Jetson; che ống kính và đẩy xoay góc camera `15°–30°`; ngắt nguồn 1 camera | Báo mất `Heartbeat ≤ 2 phút`; báo `Tamper ≤ 60 s`; báo mất RTSP `≤ 30 s` (kênh kỹ thuật riêng) |
| **`LT-06`** | `TC-07` + `TC-08` | Chọn ngẫu nhiên `500` khung hình ảnh đã lưu/gửi (gồm góc nghiêng, người đi xa); kiểm tra mã hóa `TLS 1.3`, `SQLCipher`, quyền truy cập | Tỷ lệ che mờ khuôn mặt kép **`≥ 95%`**; `0%` dữ liệu sinh trắc học; đọc trực tiếp file DB không khóa bị từ chối `100%` |
| **`LT-07`** | `TC-09` | Chạy đánh giá Offline trên tập `Locked Test` độc lập (`Actor & Corridor Disjoint`, kiểm `pHash/dHash`) | **`0%` rò rỉ dữ liệu**; mục tiêu bản Lite (`3–12 m`): Recall xô xát/bắt nạt **`≥ 82–85%`**, lọc đánh giỡn **`≥ 85–88%`** *(ghi nhận trung thực kết quả đo thật)* |
| **`LT-08`** | `TC-10` | Thử nghiệm hiện trường mô phỏng: ngược sáng (`WDR`), hành lang vs bậc cầu thang (`Torso-Scale`) | Cầu thang không báo sai do phép chiếu; giữ ổn định phát hiện dưới ngược sáng |

---

### BƯỚC 7 (`SOP-07`): Triển khai Hiện trường, Rà soát Pháp lý 2026 & `Shadow Mode 14 Ngày` *(GATE 3)*

**Thao tác chuẩn (không được nhảy cóc thứ tự):**
1. **Hoàn tất Pháp lý TRƯỚC KHI gắn vào trường thật (kể cả chạy tắt còi):**
   - Lập hồ sơ **DPIA**, biển báo khu vực giám sát rõ ràng và văn bản đồng thuận theo **Luật Bảo vệ dữ liệu cá nhân `91/2025/QH15`**.
   - Tham vấn pháp lý xác định nghĩa vụ đối với danh mục AI rủi ro cao theo **Quyết định `33/2026/QĐ-TTg`**.
   - Xác nhận bằng cấu hình cứng: **tắt thu âm (`audio: false`)**, **không nhận diện khuôn mặt**, **100% On-Premise**.
2. **Lắp đặt Vật lý & Hiệu chuẩn Góc máy:**
   - Đặt hộp Jetson Orin tại tủ kỹ thuật thoáng gió / hộp nhôm tản nhiệt (có đủ `NVMe`, `Pin RTC`).
   - Đấu nối **`UPS 1000VA` đồng bộ cả 3 mắt xích** (`Jetson + Switch PoE Camera + Router/AP nội bộ`).
   - Vẽ `Exclusion Mask`, cấu hình vùng `Torso-Scale` (cầu thang) hoặc chấm 4 điểm gạch lát nền (`Homography ≤ 12 m` cho hành lang phẳng), sau đó khóa ảnh nền tham chiếu `Tamper`.
3. **Chạy thử Tắt còi (`Shadow Mode`) đủ `14 ngày học` (`~3 tuần lịch`, `TC-11`):**
   - `shadow_mode: true` — hệ thống hoạt động 100%, lưu nhật ký và ảnh mờ mặt nhưng **không phát còi/không đẩy làm phiền giám thị trực**.
   - Hằng ngày xuất báo cáo tự động (không kèm hình), quản trị đối chiếu sổ sự việc của trường và gán **1 trong 3 nhãn tường minh** (`Xô xát/Bắt nạt thật`, `Đùa giỡn/Bình thường`, `Không chắc`) + ghi nhận ca bỏ sót.
   - Thực hiện **Hiệu chuẩn Cấp 1**: chỉnh ngưỡng nhạy riêng cho từng camera và khung giờ (giờ học vs giờ ra chơi) để đạt mục tiêu báo Đỏ giả **`≤ 0.4–0.6 lần/ngày học / cụm`**.
4. **Mở Vận hành Chính thức:**
   - Chỉ tắt `shadow_mode` để bật cảnh báo Push khi đạt ngưỡng báo nhầm mục tiêu và có **phê duyệt bằng văn bản của Ban giám hiệu**.
   - Áp dụng SLA trực ban: giám thị bấm **`[Đã nhận]` trong `60 giây`**, quá hạn tự động chuyển người trực dự phòng; tuyệt đối dùng câu thông báo trung lập *"Cần giáo viên xác minh"*.

---

## 4. Lộ trình Thực thi Chuẩn theo Tuần (Rút gọn từ 16 Tuần xuống 11 Tuần)

| Giai đoạn | Thời gian | Nội dung Cốt lõi | Cổng Nghiệm thu |
| :--- | :---: | :--- | :---: |
| **Giai đoạn 1 — Chuẩn bị & Benchmark** | **Tuần 1 – 2** | Cài JetPack 6 Headless lên NVMe + Pin RTC (`SOP-01`); xuất 3 model ONNX trên R7000 (`SOP-02`); biên dịch TensorRT FP16 & đo `trtexec + tegrastats` (`SOP-03`). | **`GATE 1` (`TC-12`)**: Chốt cứng số camera (`2` hay `3 cam`) |
| **Giai đoạn 2 — Dựng Pipeline Chạy sống** | **Tuần 3 – 5** | Dựng `MediaMTX + nvv4l2decoder` (`SOP-04`); ghép lần lượt 3 nấc `Pose → DyadGCN-Lite + Co-Walking Veto → YuNet Mờ mặt + Fast-Path + SQLCipher + Heartbeat/Tamper` (`SOP-05`). | Chạy thông suốt 100% luồng trên Jetson Orin |
| **Giai đoạn 3 — Dữ liệu, Tinh chỉnh & Kiểm thử Lab** | **Tuần 6 – 8** | Quay/huấn luyện tinh chỉnh `DyadGCN-Lite` trên dữ liệu trường học an toàn (`0% Data Leak`); chạy trọn bộ 8 bài test Lab `LT-01`–`LT-08` gồm **Soak Test `72 giờ`** & test rút điện `UPS 1000VA` (`SOP-06`); hoàn thiện hồ sơ DPIA/Pháp lý 2026. | **`GATE 2`**: Đạt `8/8` bài test Lab + Xong rà soát pháp lý |
| **Giai đoạn 4 — Chạy thử Hiện trường** | **Tuần 9 – 11** *(14 ngày học)* | Lắp đặt thực địa kèm `UPS 1000VA` 3 mắt xích, chạy **`Shadow Mode` 14 ngày học** tắt còi, hiệu chuẩn ngưỡng từng hành lang và trình Ban giám hiệu phê duyệt (`SOP-07`). | **`GATE 3` (`TC-11`)**: Phê duyệt văn bản bật vận hành |

---

## 5. Quy tắc Nâng cấp từ `SafeCam-Orin Lite` lên Bản Đầy đủ (Không Sửa Kiến trúc Lõi)

Nhờ giữ nguyên cấu trúc chuẩn của bộ 4 file gốc (`MediaMTX`, `DyadTube`, `JSON Schema 2.0`, `17 khớp COCO`), đội ngũ có thể bật dần các khối nâng cao chỉ khi thực sự cần thiết:

| Nhu cầu Thực tế Phát sinh sau Bản Lite | Bước Nâng cấp Tương ứng | Điều kiện Bắt buộc Trước khi Nâng |
| :--- | :--- | :--- |
| **Nhà trường yêu cầu bắt buộc có Clip MP4 6s thay vì chỉ 3 ảnh Keyframes** | Bật `H264PacketRingBuffer (12–16 s)` + Worker nền nén **`720p@10fps libx264 ultrafast`** (`nice -n 15`, khóa tối đa `2 nhân CPU`) trên Orin Nano *(hoặc `h264_nvenc` trên Orin NX)*. | Đo lại `LT-01` & `LT-03` chứng minh CPU Arm không bị quá tải làm rớt khung Pose. |
| **Kết quả `Shadow Mode` cho thấy nhánh `DyadGCN-Lite` thuần còn sót ca che khuất tay chân hoặc báo giả cao** | Bật lại **Tầng 2B Video** (`MoViNet Apache-2.0` cho bản thương mại hoặc `VideoMAE-v2-Small` cho R&D) + `ActivePairROIBuffer` (`Top-8/12`) theo đúng **Cấu hình A đầy đủ** (file `01`). | **Ablation Study** chứng minh bản 2 nhánh tăng **`≥ +2.0 điểm %` F1** hoặc giảm báo giả rõ rệt, và đo lại `trtexec` đảm bảo RAM `< 5.5 GB`. |
| **Cần đóng gói bán thương mại đại trà** | Thay `YOLO26s-pose` (`AGPL-3.0`) bằng **`RTMO-s` (`Apache-2.0`)**, huấn luyện lại `DyadGCN-Lite` 100% trên **Dataset Nhóm A**, bổ sung `mTLS`, `LUKS`, `Signed OTA`, `SBOM`. | Rà soát sạch 100% bảng bản quyền Mục 3.3 & 7.2 của [file `03`](./core/03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md). |
| **Cần kéo `> 4 cam`, tầm xa `12–20 m`, bật `Kênh W Hung khí`, hoặc giá `Orin Nano VAT` lên `~18.5–21.5 triệu`** | Chuyển thẳng sang **Cấu hình B (`SFF Edge Server RTX 4060 + UPS 1500–2000VA`)** theo [file `02`](./core/02_KE_HOACH_TONG_THE_CAU_HINH_B_R7000_VA_EDGE_SERVER.md) (kéo `8–10 cam @ 960×544`, có `NVENC`, chi phí/cam rẻ hơn hẳn). | Dùng lại toàn bộ mã nguồn Python/FastAPI/Schema — chỉ biên dịch lại `.engine` trên `RTX 4060`. |

---

## 6. Phụ lục Thực chiến: Cấu trúc Mã nguồn, File Cấu hình Mẫu & Sổ tay Xử lý Lỗi Jetson Orin

### 6.1. Cấu trúc Thư mục Dự án Chuẩn (`safecam-orin-lite/`)

```text
safecam-orin-lite/
├── configs/
│   ├── config.orin_lite.yaml       # Cấu hình chính (camera, ngưỡng, shadow_mode, privacy)
│   ├── mediamtx.yml                # Proxy đúng 1 phiên RTSP/camera
│   └── zones/                      # Đa giác Exclusion Mask & điểm gạch Homography từng cam
├── models/
│   ├── onnx/                       # 3 tệp .onnx xuất từ máy trạm R7000 + checksum SHA-256
│   └── trt/                        # .engine biên dịch trực tiếp trên Jetson Orin (gitignore)
├── src/
│   ├── ingest/                     # GStreamer nvv4l2decoder + KeyframeRingBuffer + Tamper
│   ├── perception/                 # TensorRT Pose 672x384 + ByteTrack + DyadTube + S_prio
│   ├── temporal/                   # SkeletonRingBuffer + TensorRT DyadGCN-Lite + Co-Walking Veto
│   ├── privacy/                    # Bộ Mờ mặt Kép (YuNet MIT U Pose Head +35%)
│   ├── notify/                     # Fast-Path JSON Push (TLS 1.3) + SQLCipher Queue 24h + Auto-Purge
│   └── ops/                        # Heartbeat 30s + Daily Summary + Audit Log
├── scripts/
│   ├── 01_setup_jetson_headless.sh # Tắt GUI, kiểm tra NVMe, 25W, NTP/RTC
│   ├── 02_build_trt_engines.sh     # Biên dịch & đo trtexec + tegrastats (Gate 1)
│   └── 03_run_lab_tests.py         # Chạy kiểm thử tự động LT-01..LT-08
└── deploy/systemd/
    ├── mediamtx.service
    └── safecam-lite.service        # WatchdogSec=30, Restart=always
```

### 6.2. File Cấu hình Mẫu Tối giản (`configs/config.orin_lite.yaml`)

```yaml
device:
  device_id: "orin-nano-khuB-01"
  power_mode_expected: "25W"
  shadow_mode: true                  # BẮT BUỘC true trong 14 ngày học đầu (TC-11)

cameras:
  - id: "CAM-STAIR-B2"
    rtsp_local: "rtsp://127.0.0.1:8554/cam1"
    fps: 12
    zone_type: "staircase_torso_scale"   # Hoặc "flat_floor_homography" (<= 12m)
    exclusion_mask: "configs/zones/cam1_mask.json"

pipeline:
  pose_engine: "models/trt/pose_672x384_fp16.engine"
  input_size: [672, 384]             # 16:9 không viền đen
  max_batch_size: 3                  # Khóa đúng theo kết quả Gate 1 (trtexec)
  top_k_pairs: 8                     # S_prio ưu tiên trên CPU
  dyadgcn_engine: "models/trt/dyadgcn_lite_fp16.engine"
  window_sec: 3.2                    # Chuẩn hóa theo thời gian thực
  stride_sec: 0.5
  channels:
    kinetic_K: true
    bullying_B: true
    fall_rule_F: false               # Opt-in
    weapon_W: false                  # LUÔN false trên Orin Nano 8GB
  tier2b_video_enabled: false        # Tắt ở bản Lite; chỉ bật sau Ablation
  co_walking_veto:
    enabled: true
    post_observe_sec: 1.5
    cosine_similarity_min: 0.70

privacy:
  audio_enabled: false               # Tắt mặc định theo Luật 91/2025/QH15
  face_blur_method: "YUNET_MIT_UNION_POSE_HEAD"
  yunet_onnx: "models/onnx/yunet_mit.onnx"
  yunet_conf_min: 0.15
  pose_head_expand_ratio: 0.35
  keyframes_per_event: 3             # Trước / Đỉnh / Sau
  async_mp4_enabled: false           # Tắt mặc định (Orin Nano không có NVENC)
  auto_purge_days: 30

ops:
  heartbeat_interval_sec: 30
  tamper_check_interval_sec: 10
  yellow_daily_cap: 15
  ack_deadline_sec: 60
  offline_queue_db: "/var/lib/safecam/queue_aes256.db"
```

### 6.3. Sổ tay Xử lý Nhanh 6 Lỗi Đặc thù trên Jetson Orin

| Triệu chứng Thực tế trên Jetson Orin | Nguyên nhân Hay gặp nhất | Cách Khắc phục Chuẩn |
| :--- | :--- | :--- |
| **OOM / Tiến trình bị `SIGKILL` khi mở cam thứ 3** | Quên tắt GNOME Desktop (`gdm3` ngốn `~900 MB`) hoặc bật quá nhiều buffer OpenCV trên RAM. | Chạy `SOP-01` (`multi-user.target`), kiểm tra `free -h`, khóa `max-buffers=2` trên `appsink`. |
| **FPS tụt mạnh sau 10–15 phút chạy liên tục** | Để mode `MAXN SUPER` gây quá nhiệt (`thermal throttling`) hoặc quạt không tăng vòng quay. | Khóa đúng chế độ **`25W`** qua `nvpmodel`, kiểm tra nhiệt `tegrastats` `< 80°C`, vệ sinh/cải thiện luồng gió vỏ hộp. |
| **Hình bị nhòe xanh / vỡ ô vuông bất chợt** | Camera bật `Smart Codec (H.264+)` hoặc code tự ý bỏ qua frame P/B trước decoder (`AVDISCARD_NONKEY`). | Tắt `Smart Codec` trên camera, khóa `GOP = 1–2s`, dùng `nvv4l2decoder` giải mã liên tục 100% khung. |
| **Lỗi `TensorRT engine deserialization failed`** | Copy file `.engine` build từ PC `RTX 4060` hoặc từ phiên bản JetPack khác sang. | Luôn biên dịch lại `.engine` trực tiếp trên Jetson Orin bằng `trtexec` ở `SOP-03`. |
| **Lệch giờ sự kiện sau khi cúp điện / mất mạng** | Bo mạch Jetson Orin Dev Kit thiếu **Pin RTC** hoặc chưa bật `chrony` NTP nội bộ. | Gắn pin RTC đúng chuẩn + cấu hình `chrony` đồng bộ cùng NTP Server với Camera IP (`≤ 100 ms`). |
| **Hộp chạy vài tuần thì treo ghi ổ đĩa / hỏng DB** | Chạy OS hoặc ghi `SQLite`/ảnh sự vụ trên thẻ **`microSD`** thay vì SSD. | Bắt buộc chuyển toàn bộ OS & `/var/lib/safecam` sang **`SSD M.2 NVMe`**. |
