# TỔNG QUAN KIẾN TRÚC `SAFECAM DYAD-CAUSAL` (PHIÊN BẢN NÂNG CẤP v2.0), QUY HOẠCH PHẦN CỨNG, QUẢN TRỊ RỦI RO & LUẬN ĐIỂM THUYẾT PHỤC

> **Mục đích tài liệu:** Trình bày bản kiến trúc hợp nhất **v2.0** của `SafeCam Dyad-Causal` cho bài toán **phát hiện bạo lực và bắt nạt học đường tại Việt Nam (2026)**. Tài liệu kết hợp **số liệu đo kiểm thực tế trên phần cứng thật (`RTX 4060 Laptop 8GB`)**, cơ chế khóa chặt **10 cạm bẫy kỹ thuật thực chiến**, quy trình **con người duyệt khép kín (Human-in-the-Loop) + chạy thử tắt còi 14 ngày**, lớp **bảo mật & chống mất dữ liệu chuẩn sản xuất (`mTLS`, `AES-256`, `Tamper`, `Heartbeat`, `UPS đồng bộ 3 mắt xích`)**, và tuân thủ trọn bộ **pháp lý AI & dữ liệu cá nhân mới nhất năm 2026 (`Luật 91/2025/QH15` + `Quyết định 33/2026/QĐ-TTg`)**.

**Quy ước minh bạch số liệu (áp dụng xuyên suốt bộ 4 tài liệu):**
- **`(Đo thật)`**: Số liệu đã benchmark trực tiếp trên máy thật `Lenovo Legion R7000 2024` (`Ryzen 7 8745H + RTX 4060 Laptop 8GB`, `PyTorch 2.11 + CUDA 12.8 FP16`).
- **`(Mục tiêu / Đề xuất)`**: Ngưỡng thiết kế khởi đầu, bắt buộc hiệu chỉnh trên tập kiểm định và giai đoạn chạy thử `Shadow Mode`.
- **`(Chưa kiểm chứng)`**: Chưa có phép đo trực tiếp trên phần cứng đích (ví dụ `trtexec` trên Jetson Orin Nano hoặc độ chính xác trên học sinh thật ngoài trường), buộc phải vượt cổng nghiệm thu tương ứng trước khi bật vận hành chính thức.

---

## 1. Đặt vấn đề Thực chất: 5 Nguyên nhân Kỹ thuật khiến Camera AI Học đường Thường Thất bại Ngoài Đời Thực

Khi đưa hệ thống AI nhận diện bạo lực từ phòng thí nghiệm ra trường học Việt Nam, dự án thường gãy ở **5 rào cản cốt lõi**:

1. **Báo động giả dày đặc giờ ra chơi do không tách được "Đánh giỡn" và "Đánh thật":**
   * Học sinh THCS/THPT thường xuyên nhảy khoác cổ, vỗ lưng mạnh, rượt đuổi, vật tay. Trong `0.5 – 1.5 giây` đầu va chạm, động năng vung tay và độ chồng lấp khung hình gần như trùng khớp với xô xát thật.
   * Mọi hệ thống phát còi Đỏ ngay trên một cửa sổ ngắn `1.5 – 2.5 giây` sẽ gây báo giả liên tục, khiến cán bộ trực "nhờn cảnh báo" và tắt hệ thống.
2. **Điểm mù trước "Bắt nạt ít chuyển động" và "Hung khí nguy hiểm":**
   * Nhiều vụ bắt nạt học đường diễn ra dưới dạng **ép sát góc tường, túm cổ áo, chỉ mặt đe dọa hoặc quây vòng tròn ≥ 3 người** với vận tốc tay chân thấp — các mô hình chỉ dựa vào động năng sẽ bỏ sót.
   * Ngược lại, các mô hình chỉ dùng khung xương (Pose) hoàn toàn "mù" trước **hung khí cầm tay (dao, gậy)** ở giai đoạn đầu chưa giao tranh dữ dội.
3. **Độ trễ lớn của VLM, bệnh "học vẹt phông nền" và xung đột SLA clip bằng chứng:**
   * Đưa `VLM 4B – 8B` vào đường găng trực tiếp gây độ trễ hàng chục giây, chiếm `> 5 GB VRAM` và lấy mẫu thưa (~1 ảnh/giây) dễ lọt cú đánh `150 – 250 ms`.
   * Thu nhỏ toàn khung `1080p` về `112×112` khiến học sinh ở xa chỉ còn vài chục pixel mờ, dễ học vẹt nền tường và mất độ nhạy khi sang trường khác.
   * Chờ ghi xong đoạn clip hậu sự kiện (`+3s` đến `+5s`) rồi mới gửi cảnh báo sẽ **tự động phá vỡ mục tiêu độ trễ `≤ 3.0 giây`**.
4. **Sập tải giờ cao điểm, nghẽn RTSP camera cũ và "chết ngầm" ngoài hiện trường:**
   * Giờ ra chơi, gần như 100% camera cùng có đông học sinh thức dậy đồng thời; nhiều camera/NVR cũ của trường chỉ chịu được `2 – 4` kết nối RTSP đồng thời.
   * Ngoài thực tế, **camera bị học sinh/gió đẩy lệch góc** (làm sai phép chiếu mặt sàn), **cúp điện chỉ có UPS cho máy chủ mà Switch PoE/Camera mất điện**, hoặc **hộp AI treo ngầm không ai biết** là nguyên nhân số 1 khiến hệ thống "vô dụng đúng lúc xảy ra sự cố".
5. **Vướng rào cản pháp lý AI 2026 & bản quyền phần mềm/dữ liệu khi đưa vào trường thật:**
   * Từ năm 2026, triển khai camera AI tại trường học chịu sự điều chỉnh đồng thời của **Luật Bảo vệ dữ liệu cá nhân số `91/2025/QH15`** và danh mục AI rủi ro cao theo **Quyết định `33/2026/QĐ-TTg`**.
   * Dùng `Ultralytics YOLO` (`AGPL-3.0`) hoặc tập dữ liệu phi thương mại (`RWF-2000`, `URFall`, `Le2i`) cho bản đóng gói thương mại sẽ vướng rủi ro bản quyền nghiêm trọng.

---

## 2. Triết lý Kiến trúc `SafeCam Dyad-Causal v2.0` (Đã Khóa Chặt 10 Cạm Bẫy Thực chiến)

Kiến trúc xử lý **100% nội bộ tại trường (On-Premise, Offline-First)**, loại bỏ các khối cồng kềnh không hiệu quả (`VLM 4B/8B` trên đường găng, `Depth Anything` đơn ống kính, `PhoWhisper ASR` thu âm mặc định), đồng thời tích hợp **vòng khép kín có người duyệt (Human-in-the-Loop)** và **giám sát hạ tầng 24/7**:

```mermaid
flowchart TD
    A["Camera IP / NVR Trường học\n1080p @ 12-15fps, H.264, GOP 1-2s, NTP"] --> B["MediaMTX RTSP Proxy\nĐúng 1 kết nối vào cam gốc"]
    B --> C["H264PacketRingBuffer 12-16s\nRAM cố định - Remux khi chốt sự kiện"]
    B --> D["NVDEC Giải mã Liên tục + Tamper Monitor\nGiữ sạch DPB 100%, phát hiện che/xoay cam <=60s"]
    D --> E{"Trạng thái khu vực?"}
    E -->|"Vắng người - Tier 0"| F["Suy luận GPU thưa 1 FPS\nBật 12-15 FPS ở frame kế tiếp 0ms vỡ hình"]
    E -->|"Có người - Tier 1"| G["Pose 16:9 Không Viền Đen\nYOLO26s-pose R&D / RTMO-s Apache-2.0"]
    G --> H["Hình học Thích ứng\nSàn phẳng <=15m: Homography+Kalman\nCầu thang / Lớp đông: Torso-Scale"]
    H --> I["Chấm điểm Ưu tiên Cặp S_prio\nTop-K vào ActivePairROIBuffer"]
    I --> J{"4 Kênh Kích hoạt Độc lập"}
    J -->|"Kênh K: Xung đột động năng"| K["Tầng 2: Thẩm định 3.2s\nDyadGCN-Lite + VideoMAE-v2-Small"]
    J -->|"Kênh B: Ép góc >=3s / Vây >=3"| K
    J -->|"Kênh F: Sụt thân + Nằm >=1.2s"| L["Nhánh Té ngã Độc lập\nXác nhận Ngã vs Ngồi buộc dây giày"]
    J -->|"Kênh W Tùy chọn Cấu hình B:\nHung khí >=40px trên ROI người"| W["Xác nhận 2 khung liên tiếp\nBỏ qua chờ Veto -> RED_CRITICAL"]
    K --> N["Tầng 3: Kiểm chứng Nhân quả Hậu Va chạm\nCửa sổ trượt stride 0.5s: Đèn Vàng 1.0s -> Quỹ đạo Kalman 1.5s"]
    N -->|"Co-Walking / Đổi vai đối xứng"| O["HẠ VỀ ĐÙA GIỠN - Đóng ca êm"]
    N -->|"Mơ hồ / Điểm cao 1 lần"| Y["YELLOW_REVIEW - Hàng chờ duyệt\nKhông còi, tối đa 10-15 mục/ngày, SLA 24h"]
    N -->|"Bất đối xứng / Co thủ / Vây kín 2 cửa sổ"| P["RED_CONFIRMED 2.5-3.0s\nFast-Path Push + Ảnh mờ mặt kép"]
    L --> P
    W --> P
    P --> Q["Worker Nền Bất đồng bộ\nYuNet MIT / SCRFD R&D + Pose Mờ mặt Kép >=95%\nAsync Clip MP4 AES-256 + Audit Log"]
    P --> HLB["Giám thị: Đã nhận <=60s\nGán 1 trong 3 nhãn huấn luyện"]
    Y --> HLB
    HLB --> AL["Vòng Học lại An toàn\nTập Neo + Bộ Vàng + Shadow 7 ngày + Duyệt"]
    D -.->|"Heartbeat 30s + Lỗi cam/UPS"| OPS["Giám sát Sức khỏe & Offline Queue 24h\nMất tín hiệu >2 phút báo Quản trị"]
```

### Bảng Khóa Chặt 10 Cạm Bẫy Kỹ thuật Thực chiến trong `SafeCam v2.0`

| # | Cạm bẫy thường làm gãy hệ thống | Cơ chế Khóa chặt trong `SafeCam Dyad-Causal v2.0` |
| :-: | :--- | :--- |
| **1** | **Vỡ nhòe hình GOP** khi bật/tắt nóng cờ `AVDISCARD_NONKEY` lúc chuyển ngủ ↔ thức. | **`NVDEC` giải mã ngầm liên tục** (`< 3W`, `0%` CUDA) giữ nguyên bộ đệm `DPB`; Tầng 0 chỉ hạ tần suất gọi GPU AI xuống `1 FPS` và bật lên `12–15 FPS` ở frame kế tiếp (`~66–83 ms`) sạch 100%. |
| **2** | **Tràn bộ đệm cặp giờ ra chơi** (40 học sinh tạo 30–50 cặp đi bộ lấp hết FIFO `6 slot`). | Chấm điểm ưu tiên động năng/ép góc **`S_prio` trên CPU (`< 0.05 ms`)** loại ngay cặp đi bộ đều; giữ hàng đợi ưu tiên **`Top-12` cặp (Cấu hình A = `43.3 MB`)** và **`Top-32` cặp (Cấu hình B = `115.5 MB`)**. |
| **3** | **Lãng phí 43.75% tính toán** khi ép khung 16:9 vào ô vuông `640×640`. | Dùng kích thước 16:9 gốc: **`960×544` ở Cấu hình B** (`×2.27` điểm ảnh thật so với `640×360`, rõ tới `18–20 m`) và **`672×384` ở Cấu hình A** (xóa hết viền đen, tối ưu tầm `3–12 m`). |
| **4** | **Tráo ID khi mặc đồng phục & lệch miền khi bôi đen nền.** | Gom thành **Ống Cặp Đôi `DyadTube(min_id, max_id)`** miễn nhiễm tráo ID nội bộ; cắt **ROI RGB tự nhiên mở rộng `+25%` biên** giữ ngữ cảnh tường/vòng vây đúng phân phối gốc `VideoMAE-v2` (kiểm chứng qua **Ablation Study**). |
| **5** | **Sai số Homography hàng mét** ở cầu thang 3D, khi nhảy rời sàn hoặc cự ly xa. | **Chỉ bật `Homography + Kalman Filter + Jump-Clamp` trên sàn phẳng `≤ 15 m`**; chuyển sang **`Torso-Scale`** cho bậc cầu thang 3D, ngoài `15 m` và chế độ lớp học đông có bàn ghế. |
| **6** | **Mù hung khí & xung đột SLA 3s vs clip hậu sự kiện.** | Bổ sung **Kênh W Hung khí tùy chọn** (Cấu hình B, chạy cách nhịp trên ROI người, vật `≥ 40 px`, bỏ qua Veto lên `RED_CRITICAL`); chuẩn hóa **cửa sổ trượt chồng lấp (`3.0–3.2 s` theo thời gian thực, `stride = 0.5 s`, có sẵn `1.5 s` tiền sự kiện)** để chốt 2 cửa sổ tại `t + 2.5 s` và tách **Fast-Path (`JSON + ảnh mờ mặt < 150 KB`, `≤ 3.0 s`)** khỏi **Async Clip MP4** ở luồng nền. |
| **7** | **Lộ mặt góc nghiêng / hậu cảnh** nếu chỉ làm mờ theo 5 điểm mắt-mũi Pose. | **Bộ Mờ mặt Kép (`YuNet OpenCV Zoo [MIT thương mại]` / `SCRFD-500M [chỉ R&D]` `conf ≥ 0.15` ∪ `Elip Đầu–Vai +35% từ Pose` + quán tính 8 frame)** đảm bảo che kín **`≥ 95%`** khuôn mặt trước khi lưu SSD/gửi thông báo. |
| **8** | **Chết ngầm, camera bị đẩy lệch góc, mất điện mất hình.** | **Heartbeat mỗi 30 giây** (mất `> 2 phút` báo quản trị); **Tamper Detection `≤ 60 s`** (phát hiện che/xoay làm lệch Homography); **Offline Store-and-Forward `AES-256 ≥ 24h`**; **UPS nuôi đồng bộ cả 3 mắt xích (`1000VA` cho Cấu hình A / `1500–2000VA` cho Cấu hình B)**. |
| **9** | **Nhờn cảnh báo & "tự đầu độc" mô hình khi học lại.** | Áp dụng **3 mức cảnh báo (`RED` / `YELLOW_REVIEW` / `NORMAL`)**, **chạy thử tắt còi `Shadow Mode` 14 ngày học** (Tuần 13–16), SLA duyệt 24h & báo tồn đọng 7 ngày; vòng học lại chỉ dùng **3 nhãn tường minh + Tập Neo + Bộ Vàng (Golden Set) + Shadow 7 ngày + Rollback**. |
| **10** | **Vướng pháp lý AI 2026 & bản quyền trọng số/dataset.** | Tuân thủ **`Luật 91/2025/QH15`** + rà soát **`Quyết định 33/2026/QĐ-TTg` (AI rủi ro cao)**; tắt thu âm mặc định; **sạch 100% bản quyền trọng số thương mại** (`RTMO-s Apache-2.0`, `YuNet MIT` thay `SCRFD-500M`, thay/cấp phép Tầng 2B thay trọng số `VideoMAE-v2` `CC-BY-NC-4.0`) và **tách rạch ròi Dataset Nhóm A (thương mại) vs Nhóm B (chỉ R&D)**. |

---

## 3. Số liệu Đo Chuẩn Thực tế & So sánh Cấu hình A vs. Cấu hình B

### 3.1. Số liệu Đo Thực nghiệm Trực tiếp `(Đo thật)` trên `Lenovo Legion R7000 2024` (`RTX 4060 Laptop 8GB`)

Đo trọn gói (`CPU → H2D → Suy luận PyTorch 2.11 CUDA 12.8 FP16 → Hậu xử lý → D2H trả CPU`):

| Mô hình & Cấu hình `(Đo thật trên RTX 4060 Laptop 8GB)` | Mean Latency | P50 / P95 | Thông lượng | VRAM Ghi nhận (`PyTorch` / `nvidia-smi`) |
| :--- | :---: | :---: | :---: | :--- |
| **`YOLO26s-pose` (`672×384` 16:9, `batch = 1`)** | **`16.60 ms`** | `16.40` / `18.89 ms` | `60.2 FPS` | Nền Win11: `814 MB` → Sau nạp YOLO: `1,536 MB` |
| **`YOLO26s-pose` (`672×384` 16:9, `batch = 4`)** | **`20.02 ms`** | `20.04` / `23.50 ms` | **`199.8 FPS`** | *(Bao gồm toàn bộ CUDA runtime context)* |
| **`YOLO26s-pose` (`960×544` 16:9, `batch = 1`)** | **`18.22 ms`** | `18.44` / `23.23 ms` | `54.9 FPS` | — |
| **`YOLO26s-pose` (`960×544` 16:9, `batch = 4`, frame CCTV thật)** | **`25.95 ms`** | `26.19` / `31.32 ms` | **`154.2 FPS`** | **Điểm ngọt tối ưu trên bus `128-bit` của RTX 4060** |
| **`YOLO26s-pose` (`960×544` 16:9, `batch = 8`)** | **`51.65 ms`** | `50.46` / `56.67 ms` | `154.9 FPS` | *Đã bão hòa so với `batch=4`, khóa `batch ≤ 4`* |
| **`DyadGCN-Lite` (`1.64M` params, 2 người, `T=48`)** | **`2.67 ms`** | `2.32` / `5.35 ms` | `~374 cặp/giây` | `< 40 MB` tăng thêm |
| **`VideoMAE-v2-Small` (`22.49M`, `16×224×224` = `1,568` tokens)** | **`12.67 ms`** | `13.99` / `15.36 ms` | **`~78.9 cặp/giây`** | Alloc `190.5 MB` / Reserved **`230.0 MB`** |
| **`VideoMAE-v2-Base` (`87.45M`, `16×224×224` = `1,568` tokens)** | **`31.25 ms`** | `31.89` / `37.19 ms` | `~32.0 cặp/giây` | Alloc `438.4 MB` / Reserved **`522.0 MB`** *(Dự phòng TRT `~1.0–1.2 GB`)* |

> **Quyết định rút trực tiếp từ số đo thật:**
> 1. **Chốt `VideoMAE-v2-Small (22.5M)` làm mặc định cho giai đoạn R&D / Pilot** (`12.67 ms`, nhanh gấp **2.47 lần** bản `Base`, tiết kiệm hơn nửa VRAM); khi đóng gói thương mại chuyển sang `MoViNet` (`Apache-2.0`) / `Swin3D-T` (`BSD-3`) / `DyadGCN-Lite` thuần (sau Ablation) hoặc xin cấp phép thương mại do trọng số `VideoMAE-v2` trên Hugging Face mang `CC-BY-NC-4.0`.
> 2. **Định cỡ số camera theo tải đỉnh 100% giờ ra chơi:** `RTX 4060` chạy chuẩn xác, mát mẻ ở **`8 camera @ 12–15 FPS`** (`96–120 FPS` tổng, chiếm `50–62%` GPU, chừa `~38–50%` GPU cho Tầng 2 + Kênh W tùy chọn) hoặc tối đa **`10 camera @ 12 FPS`** trên Ubuntu Server.

### 3.2. So sánh Trực diện: Cấu hình A vs. Cấu hình B

| Tiêu chí Đối chiếu | **Cấu hình A — Nhúng Tiết kiệm Điện** (`Jetson Orin Nano 8GB Super 25W`) | **Cấu hình B — Máy chủ Biên Cụm Trường (Khuyên dùng số 1)** (`R7000 RTX 4060` / `SFF RTX 4060 + UPS`) |
| :--- | :--- | :--- |
| **Số luồng chịu tải 100% giờ ra chơi** | **`3 cam @ 12 FPS`** *(tối đa `4 cam @ 10 FPS`, bắt buộc đo `trtexec` chốt ở Tuần 2 — chưa kiểm chứng)* | **`8 cam @ 12–15 FPS`** *(hoặc `10 cam @ 12 FPS` trên Ubuntu Headless — dựa trên số đo thật)* |
| **Tầm nhìn tin cậy dọc hành lang** | **`3 – 12 mét`** (`672×384`, hành lang hẹp, chiếu nghỉ) | **`3 – 20 mét`** (`960×544`, hành lang dài, nhà xe, sân trường vừa) |
| **Tầng 2A + 2B (Sau Ablation)** | `DyadGCN-Lite` + `VideoMAE-v2-Small` R&D / `MoViNet` thương mại *(dự kiến `~45–65 ms/cặp` TRT FP16 — chưa kiểm chứng)* | `DyadGCN-Lite` (`2.67 ms` đo thật) + `VideoMAE-v2-Small` R&D (`12.67 ms` đo thật) / `MoViNet` thương mại |
| **Kênh W: Hung khí (`≥ 40 px`)** | **Tắt** *(tránh vỡ ngân sách 8GB Unified RAM / 25W)* | **Tùy chọn (`Off-by-Default`)**, chạy cách nhịp 2–3 frame trên ROI người (`≤ 8–10 m`, chưa đo thật) |
| **Mờ mặt kép + Nén Async Clip** | Worker CPU ưu tiên thấp (`nice -n 15`, `YuNet MIT` / `SCRFD` R&D, `720p@10fps libx264`, `~0.8–1.0 s`, không có `NVENC`) | GPU `YuNet (MIT)` / `SCRFD-500M` (R&D) + **`h264_nvenc`** (`1080p@15fps`, **`< 120 ms`**, `~0%` CPU) |
| **Giám sát, Bảo mật & Offline** | `Heartbeat 30s`, `Tamper ≤ 60s`, `mTLS`, `AES-256`, `Offline Queue ≥ 24h`, `Pin RTC` | Đầy đủ như Cấu hình A + dễ mở rộng **Multi-Cam Correlation** (nhiều Edge Box về 1 Dashboard) |
| **Chi phí trên mỗi Camera** | `~3.5 – 5.8 triệu/cam` *(chưa gồm `UPS 1000VA` đồng bộ)* | **`~2.2 – 3.1 triệu/cam`** *(đã gồm `UPS 1500–2000VA` nuôi đủ 30 phút, vẫn rẻ hơn hẳn Cấu hình A!)* |
| **Chỉ tiêu Mục tiêu `(Mục tiêu sau Pilot)`** | • Recall xô xát/bắt nạt `≤ 12m`: `≥ 85%`; F1: `88–91%`<br>• Lọc đánh giỡn: `≥ 88%`<br>• Báo Đỏ giả: `≤ 0.4–0.8 lần/ngày/cụm` | • Recall xô xát/bắt nạt `≤ 20m`: `≥ 88%`; F1: `91–94%`<br>• Lọc đánh giỡn: `≥ 91%`<br>• Báo Đỏ giả: `≤ 0.3–0.5 lần/ngày/cụm 8 cam` |
| **Lưu trữ & Điện năng** | Bắt buộc **SSD `M.2 NVMe`** + Pin RTC + **`UPS 1000VA`** \| Hộp AI `15–25W` *(3 mắt xích `~60–70W`)* | **SSD `M.2 NVMe`** + **`UPS 1500–2000VA`** đồng bộ 3 mắt xích \| Máy chủ `95–135W` *(3 mắt xích `~190–240W`)* |

> **Phạm vi chế độ Lớp học đông (40–50 học sinh ngồi bàn ghế):** Cả hai cấu hình tối ưu Đợt 1 cho **hành lang, cầu thang, nhà xe, sân trường**. Nếu nhà trường yêu cầu lắp trong lớp học đông, bắt buộc áp dụng **Cổng kiểm thử che khuất lớp học** tại [03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md](./03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md) (đặt camera cao nhìn dọc lối đi, đạt tỷ lệ Pose tìm thấy `≥ 80%` người hàng cuối; nếu không đạt phải lắp **2 camera chéo góc**, không dùng 1 góc đơn lẻ).

---

## 4. Quy hoạch Phần cứng & Bóc tách Chi phí Trung thực tại Việt Nam (2026)

Tách bạch rõ 2 giai đoạn đầu tư và **bắt buộc tính đủ phụ kiện vận hành (SSD NVMe, Pin RTC, UPS đồng bộ 3 mắt xích)**:
* **Giai đoạn R&D & Thí điểm đầu tiên:** Tận dụng 100% máy **`Lenovo Legion R7000 2024`** sẵn có (**`0 VNĐ`** chi phí phần cứng mới), cứng hóa nguồn/nhiệt theo mục 4.1 của [Cấu hình B](./02_KE_HOACH_TONG_THE_CAU_HINH_B_R7000_VA_EDGE_SERVER.md).
* **Giai đoạn Lắp đặt Cố định 24/7 cho Trường học:** Chuyển sang thiết bị chuyên dụng có **`BIOS Restore on AC Power Loss`**, không pin Lithium và có **UPS đồng bộ**:

### 4.1. Phân khúc Cấu hình A (`3 – 4 Camera`)

| Phương án Phần cứng | Cấu hình Thực tế | Giá Thị trường VN (Minh bạch 2026) | Khuyến nghị Sử dụng |
| :--- | :--- | :---: | :--- |
| **A0 — Lab / Thử nghiệm:** `Jetson Orin Nano 8GB Super Dev Kit` | Bo mạch hãng + **SSD M.2 NVMe 256GB** + vỏ hợp kim + **pin RTC** *(không dùng thẻ SD)* | `~10.5 – 12.5 triệu` *(hàng nhập/xách tay)* hoặc **`~18.5 – 21.5 triệu`** *(phân phối VAT chính hãng sau đợt tăng giá niêm yết 399 USD từ 07/2026)* | **Cần lấy báo giá thực tế trước khi mua!** Nếu giá phân phối VAT lên `~20 triệu` chỉ kéo 3–4 cam, **nên chuyển thẳng sang A2 hoặc B1** hiệu quả gấp 2–3 lần! |
| **A1 — Công nghiệp Treo tường:** `Seeed reComputer J3011` *(hoặc `Advantech MIC-711-ON`)* | Mô-đun Orin Nano 8GB vỏ nhôm **Fanless**, SSD NVMe, tự kích nguồn | `~13.5 – 19.5 triệu VNĐ` *(tùy VAT & biến động giá 2026)* | Chỉ dùng khi bắt buộc lắp hộp kín ngoài hành lang/cầu thang không quạt, nhiều bụi phấn. |
| **A2 — Thay thế Kinh tế Đặt Phòng Bảo vệ:** `SFF PC Phổ thông (i3-12100F + RTX 3050 8GB)` | Nguồn ATX `450W` có PCIe, `16GB RAM`, `NVMe 512GB`, `RTX 3050 8GB` + **`UPS 1500VA`** | **`~14.5 – 17.0 triệu VNĐ`** *(đã gồm UPS 1500VA nuôi 3 mắt xích)* | Rẻ hơn Orin Nano phân phối VAT, mạnh gấp đôi, có `NVENC`, kéo ổn định `5 – 6 camera`. |

### 4.2. Phân khúc Cấu hình B (`8 – 10 Camera`, Thay thế Laptop R7000 khi Lắp Cố định)

| Phương án Phần cứng | Cấu hình Chi tiết & Lưu ý Kỹ thuật | Giá Thị trường VN (Đã gồm UPS 1500–2000VA) | Lý do Thuyết phục Vượt trội |
| :--- | :--- | :---: | :--- |
| **B1 — Khuyên dùng số 1:** `Custom SFF Edge Box + RTX 4060 8GB Desktop + UPS 1500–2000VA` | `i5-12400F / R5 5600` + `32GB RAM` + `NVMe 512GB` + **`RTX 4060 8GB (115W Ada)`** + Vỏ lọc bụi + Nguồn `550W 80+ Bronze` + **`UPS 1500–2000VA` (2–3 bình 9Ah)** | • **Mới 100% chính hãng:** **`~21.0 – 25.0 triệu VNĐ`**<br>• **Tối ưu chi phí (GPU lướt còn BH hãng):** **`~17.5 – 20.5 triệu VNĐ`** | Giá chỉ nhỉnh nhẹ so với 1 bộ Orin Nano phân phối VAT (chưa UPS) nhưng kéo tới **8–10 camera**, đủ điện dự phòng `≥ 30 phút`, có `NVENC`, `BIOS tự bật sau cúp điện`, mát hơn laptop `15–20°C`, sửa chữa trong 30 phút. |
| **B2 — Đặt Khay Tủ Rack Mỏng:** `Compact SFF (Nguồn SFX ≥ 450W) + RTX 4060 Low-Profile 8GB + UPS 1500–2000VA` | Vỏ SFF `5–7 lít` dùng **nguồn chuẩn `SFX ≥ 450W` CÓ đầu nguồn phụ PCIe 8-pin** *(CẤM gắn vào thùng máy bộ văn phòng cũ nguồn 180–260W!)* + **`UPS 1500–2000VA`** | **`~22.0 – 26.0 triệu VNĐ`** | Đút gọn khay tủ mạng `19-inch` cạnh đầu ghi NVR, đảm bảo cấp điện GPU và dự phòng 30 phút an toàn 24/7. |
| **B3 — Công nghiệp Không Quạt Cao cấp:** `Seeed reComputer Industrial J4012 (Orin NX 16GB)` | `Orin NX 16GB` (`100 TOPS`, đủ `NVDEC + NVENC`), vỏ nhôm Fanless `60°C`, `25W` *(chưa gồm `UPS 1000VA`)* | **`~23.0 – 27.5 triệu VNĐ`** | Dành cho tủ kỹ thuật không điều hòa yêu cầu tiêu chuẩn công nghiệp không quạt (`6 – 8 cam`). |

> **Quy tắc Vàng về Bộ lưu điện UPS (Định cỡ đúng tải thật để đạt `TC-05 ≥ 30 phút`):** Bộ lưu điện **phải đấu nối nuôi đồng bộ cả 3 thiết bị**: **(1) Máy chủ/Hộp AI + (2) Switch PoE cấp nguồn cho Camera IP + (3) Router/Access Point phát Wi-Fi nội bộ cho giám thị**.
> - **Cấu hình B (`~190–240W` tổng tải 3 mắt xích:** `SFF RTX 4060 ~115–140W` + `Switch PoE 8–10 cam ~60–85W` + `Router/AP ~10–15W`): Bắt buộc dùng **`UPS 1500VA – 2000VA` (2–3 bình 12V 9Ah)** để duy trì thực tế **`≥ 30 phút`** kể cả sau 1–2 năm suy hao pin *(lưu ý: `UPS 1000VA` phổ thông ở tải `~220W` chỉ trụ được `~12–20 phút`, không đạt `TC-05`)*.
> - **Cấu hình A (`~60–70W` tổng tải 3 mắt xích:** `Orin Nano ~25W` + `Switch PoE 3–4 cam ~25–35W` + `Router ~10W`): Dùng **`UPS 1000VA`** bảo đảm duy trì **`≥ 30–45 phút`**.

---

## 5. Ma trận Quản trị Rủi ro Trung thực (`R1 – R10`)

Mức độ xếp hạng là đánh giá kỹ thuật trước khi chạy Pilot hiện trường (không thay thế kết quả đo kiểm):

| Mã | Rủi ro Cốt lõi | Mức độ Trước Kiểm soát | Biện pháp Kiểm soát đã Tích hợp trong v2.0 | Trạng thái & Rủi ro Còn lại |
| :-: | :--- | :---: | :--- | :--- |
| **R1** | Báo động giả dày đặc giờ ra chơi (đùa giỡn) | **Rất cao** | `Co-Walking Veto` + `Kalman` hậu va chạm `1.5s`, phân mức `YELLOW_REVIEW`, chạy thử **tắt còi `Shadow Mode` 14 ngày** hiệu chỉnh ngưỡng từng góc. | Giảm mạnh; cần đo thực tế trên 14 ngày Pilot trước khi bật còi. |
| **R2** | Lệch miền dữ liệu (người lớn diễn vs học sinh thật; tập test quá nhỏ) | **Cao** | `Temporal Speed Warping 1.15–1.45×`, trộn tập CCTV thật hợp pháp, tách `Actor & Corridor Disjoint`, nâng cỡ mẫu nghiệm thu lên **`≥ 100` ca dương tính độc lập**. | Độ chính xác trên học sinh thật chỉ chốt sau Pilot (`Chưa kiểm chứng`). |
| **R3** | Che khuất đám đông / góc mù (nhất là lớp học đông) | **Cao** | Khung 16:9 `960×544`, `DyadTube` chống tráo ID, ROI RGB `+25%` biên; chế độ lớp học đông bắt buộc đạt Pose hàng cuối `≥ 80%` (không đạt phải thêm cam thứ 2). | Góc chết vật lý của 1 camera không thể giải hoàn toàn bằng AI. |
| **R4** | Bỏ sót hành vi có hung khí nguy hiểm | **Cao** | Bổ sung **Kênh W Hung khí tùy chọn** trên Cấu hình B (`ROI người`, xác nhận 2 khung → `RED_CRITICAL`). | Chỉ tin cậy vật `≥ 40 px` ở cự ly `≤ 8–10 m` (`Chưa đo thật`). |
| **R5** | Vướng pháp lý AI & dữ liệu trẻ em 2026 (`Luật 91/2025` + `QĐ 33/2026`) | **Cao** | Rà soát pháp lý **trước khi chạy thử (kể cả tắt còi)**; DPIA; tắt thu âm mặc định; mờ mặt kép `≥ 95%`; không nhận diện danh tính; nhãn trung lập. | Cần luật sư xác nhận nghĩa vụ đánh giá sự phù hợp theo `QĐ 33/2026/QĐ-TTg`. |
| **R6** | Hộp AI treo ngầm / Camera bị đẩy lệch góc (hỏng `Homography`) | **Trung bình – Cao** | **`Heartbeat 30s`** (mất `> 2 phút` báo quản trị), **`Tamper Detection ≤ 60s`**, `systemd` + hardware watchdog tự phục hồi `≤ 60s`. | Đã khóa ở kiến trúc; kiểm chứng bằng `TC-05`, `TC-06`. |
| **R7** | Mất điện / Đứt mạng nội bộ làm mất bằng chứng | **Trung bình – Cao** | **UPS nuôi đồng bộ 3 mắt xích** `≥ 30 phút` + **`Offline Store-and-Forward AES-256 ≥ 24h`** + `BIOS Restore on AC Power Loss`. | Kiểm chứng bằng `TC-04`, `TC-05`. |
| **R8** | Vỡ hiệu năng khi triển khai Cấu hình A (`Orin Nano 8GB`) | **Trung bình – Cao** | Tắt Kênh W trên Orin Nano, tắt GUI, chạy NVMe, **Cổng `trtexec` Tuần 2** chốt cứng 3 hay 4 cam; nếu giá phân phối VAT cao → chuyển A2/B1. | `Chưa kiểm chứng` cho tới khi đo `trtexec` thật trên bo mạch. |
| **R9** | Vòng học lại làm tụt độ nhạy (`Catastrophic Forgetting`) hoặc quá tải duyệt | **Trung bình** | Hàng chờ `YELLOW_REVIEW` trần `10–15 mục/ngày`, SLA `24h`, báo tồn `7 ngày`; học lại có **Tập Neo + Bộ Vàng + Shadow 7 ngày + Rollback**. | Kiểm chứng cơ chế chặn bản xấu cố ý ở giai đoạn tích hợp. |
| **R10** | Vi phạm bản quyền mã nguồn, **trọng số pretrained** hoặc dataset khi thương mại hóa | **Trung bình – Cao** | Chuyển sạch toàn bộ stack thương mại: **`RTMO-s` (`Apache-2.0`)**, **`YuNet` (`MIT` cả weights)** thay `SCRFD-500M`, thay thế/cấp phép Tầng 2B cho trọng số `VideoMAE-v2` (`CC-BY-NC-4.0`) và chỉ huấn luyện bằng **Dataset Nhóm A sạch bản quyền** (loại `RWF-2000`, `UBI-Fights`, `AIRTLab` chưa xác nhận, `URFall`, `Le2i`). | Đã khóa sạch lộ trình chuyển đổi toàn bộ mã nguồn, trọng số & dataset. |

---

## 6. Bộ Lập luận Thuyết phục & Trả lời Phản biện (8 Câu hỏi Thực chiến nhất)

1. **Hỏi: *"Tại sao không đẩy video lên AI đám mây hoặc chạy mô hình VLM lớn cho thông minh?"***
   * **Trả lời:** Ba lý do không thể thỏa hiệp: **(1) Pháp lý:** Theo **Luật Bảo vệ dữ liệu cá nhân `91/2025/QH15`**, hình ảnh trẻ em là dữ liệu nhạy cảm, không được tự ý truyền video thô ra đám mây bên ngoài; **(2) Độ trễ & Độ nhạy:** VLM cục bộ mất `20–30 giây`/vụ và chỉ lấy mẫu thưa ~1 ảnh/giây nên dễ lọt cú đánh `0.2 giây`; **(3) Chi phí:** Xử lý 100% nội bộ chốt cảnh báo qua Fast-Path trong `2.5–3.0 giây` (đo thật Tầng 2 chỉ `15.34 ms/cặp`) với `0 đồng` phí đám mây hàng tháng.
2. **Hỏi: *"Làm sao tránh cảnh báo giả giờ ra chơi và tránh làm quá tải giám thị?"***
   * **Trả lời:** Kết hợp 3 tầng lọc: **(1)** Không báo Đỏ ngay giây đầu tiên — quan sát thêm `1.5 giây` quỹ đạo `Kalman` để **`Co-Walking Veto`** đóng êm các ca đùa giỡn đi song song; **(2)** Tách các ca lấp lửng vào hàng chờ **`YELLOW_REVIEW` không còi** (giới hạn `10–15 mục/ngày`, SLA 24h) và chạy **`Shadow Mode` tắt còi 14 ngày** để tinh chỉnh ngưỡng riêng từng hành lang; **(3)** Đẩy thông báo Push nội bộ kèm ảnh mờ mặt tới **điện thoại giám thị đi tuần** (quá 60s không ai bấm *"Đã nhận"* tự chuyển người dự phòng).
3. **Hỏi: *"Nếu học sinh dùng hung khí (dao, gậy) hoặc ép góc ít chuyển động thì hệ thống có mù không?"***
   * **Trả lời:** Không. Ép góc/quây hội đồng được bắt riêng bằng **Kênh B** (khoảng cách áp sát `≥ 3s` hoặc `≥ 3` người bao vây). Với nhu cầu phát hiện hung khí, **Cấu hình B (`RTX 4060`)** kích hoạt thêm **Kênh W** chạy cách nhịp trên ROI người (`vật ≥ 40 px`, cự ly `≤ 8–10 m`), xác nhận 2 khung liên tiếp sẽ bỏ qua chờ Veto và báo **`RED_CRITICAL`** ngay lập tức.
4. **Hỏi: *"Camera IP cũ của trường chỉ mở tối đa 2 luồng RTSP, gắn AI có làm treo đầu ghi NVR không?"***
   * **Trả lời:** Không. `MediaMTX` đóng vai trò trạm trung chuyển duy nhất — chỉ lấy **đúng 1 kết nối RTSP** từ mỗi camera/kênh NVR rồi nhân bản trong RAM cho AI và WebRTC mà không tăng tải lên camera gốc.
5. **Hỏi: *"Chuyện gì xảy ra nếu cúp điện, đứt mạng, hộp AI bị treo, hoặc học sinh cố tình đẩy xoay camera?"***
   * **Trả lời:** Hệ thống thiết kế theo chuẩn **Offline-First & Self-Monitoring**: **(1)** **UPS nuôi đồng bộ cả 3 mắt xích** (Edge + Switch PoE Camera + Router) tối thiểu `30 phút`, tự bật lại khi có điện; **(2)** Mất mạng lưu đệm **`AES-256` cục bộ ≥ 24 giờ** rồi tự gửi bù đúng thứ tự; **(3)** **`Heartbeat` mỗi 30 giây** báo quản trị trong `≤ 2 phút` nếu hộp chết ngầm; **(4)** **`Tamper Detection`** đối chiếu nền gốc để báo kỹ thuật trong `≤ 60 giây` nếu camera bị che hoặc xoay lệch làm hỏng phép chiếu mặt sàn.
6. **Hỏi: *"Hệ thống tự học lại có bị 'học hư' khi người trực bấm nhầm nhãn không?"***
   * **Trả lời:** Không. Nút *"Đã xem"* tuyệt đối không dùng làm nhãn học; vòng học lại chỉ nhận **3 nhãn huấn luyện tường minh**, trộn với **Tập Neo có đồng thuận**, bắt buộc qua cổng **Bộ Vàng cố định (Golden Set — Recall không giảm quá 1 điểm %, báo nhầm không tăng)**, chạy **Shadow Mode 7 ngày** và **chỉ quản trị duyệt mới kích hoạt**, luôn giữ sẵn 2 bản để quay lui tức thì.
7. **Hỏi: *"Chi phí phần cứng như vậy có đắt quá không so với việc mua thiết bị nhúng Jetson?"***
   * **Trả lời:** Ngược lại. Một bộ **Cấu hình B (`SFF RTX 4060 + UPS 1500–2000VA`, `17.5–25.0 triệu`)** kéo tới **8–10 camera @ 1080p (`~2.2–3.1 triệu/cam`, đã gồm UPS nuôi đồng bộ 3 mắt xích ≥ 30 phút)**, rẻ hơn nhiều so với mua từng hộp Jetson Orin Nano phân phối VAT (`~18.5–21.5 triệu` chưa UPS mà chỉ kéo được 3–4 cam), lại mạnh hơn, có `NVENC` và dễ thay linh kiện.
8. **Hỏi: *"Vấn đề pháp lý năm 2026, quyền riêng tư học sinh và bản quyền mã nguồn mở xử lý thế nào?"***
   * **Trả lời:** Khóa sạch 3 lớp: **(1) Pháp lý 2026:** Lập hồ sơ DPIA tuân thủ **Luật BVDLCN `91/2025/QH15`**, rà soát nghĩa vụ theo **Quyết định `33/2026/QĐ-TTg` (AI rủi ro cao)** trước khi đưa vào trường thật (kể cả chạy thử không còi), tắt thu âm mặc định, không nhận diện khuôn mặt; **(2) Quyền riêng tư:** Mờ mặt kép `YuNet (MIT)` + Pose đạt `≥ 95%`, mã hóa `TLS 1.3/mTLS + AES-256`, `Audit Log` bất biến 12 tháng, tự hủy `14–30 ngày`; **(3) Bản quyền trọn gói:** Bản thương mại dùng 100% stack sạch cả mã nguồn lẫn trọng số (`RTMO-s Apache-2.0` + `YuNet MIT` + Tầng 2B thương mại `MoViNet`/`Swin3D-T` hoặc `DyadGCN-Lite` thuần + chỉ **Dataset Nhóm A hợp pháp**).

---

## 7. Danh mục 4 Hồ sơ Chi tiết trong Bộ Kế hoạch Này

1. **[00_TONG_QUAN_KIEN_TRUC_PHAN_CUNG_VA_LUAN_DIEM_THUYET_PHUC.md](./00_TONG_QUAN_KIEN_TRUC_PHAN_CUNG_VA_LUAN_DIEM_THUYET_PHUC.md)** *(Tài liệu hiện tại)*: Tổng quan kiến trúc v2.0, bảng khóa 10 cạm bẫy kỹ thuật, số đo thật trên RTX 4060, chi phí phần cứng + UPS 3 mắt xích, ma trận rủi ro `R1–R10` và 8 luận điểm phản biện.
2. **[01_KE_HOACH_TONG_THE_CAU_HINH_A_JETSON_ORIN_NANO.md](./01_KE_HOACH_TONG_THE_CAU_HINH_A_JETSON_ORIN_NANO.md)**: Kế hoạch chi tiết **Cấu hình A (`Jetson Orin Nano 8GB Super 25W` — `3–4 camera`)** kèm ngân sách 8 GB Unified RAM, cổng đo `trtexec`, Heartbeat/Tamper, Offline Queue 24h và lược đồ JSON chuẩn.
3. **[02_KE_HOACH_TONG_THE_CAU_HINH_B_R7000_VA_EDGE_SERVER.md](./02_KE_HOACH_TONG_THE_CAU_HINH_B_R7000_VA_EDGE_SERVER.md)**: Kế hoạch chi tiết **Cấu hình B (`R7000 RTX 4060` & `SFF Edge Server + UPS 1500–2000VA` — `8–10 camera`)** kèm Kênh W hung khí tùy chọn, kiến trúc mở rộng đa cụm, Fast-Path vs Async Clip và lộ trình 12 tuần MVP → Tháng 4 `Shadow Mode` → Tháng 5–6 thương mại.
4. **[03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md](./03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md)**: **7 Quy chuẩn Bắt buộc** về Camera/UPS/Tamper, Hình học sàn/cầu thang/lớp học đông, Dữ liệu & Bản quyền Dataset Nhóm A/B, Học lại an toàn, Quy trình Trực ban & `Shadow Mode 14 ngày`, Bảo mật sâu, Pháp lý 2026 (`91/2025/QH15` + `33/2026/QĐ-TTg`) + Bản quyền toàn bộ stack trọng số, và **Bộ 12 Cổng Kiểm thử Nghiệm thu (`TC-01`–`TC-12`)**.
