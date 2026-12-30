# QUY CHUẨN BẮT BUỘC ĐỂ ĐẠT KPI THẬT NGOÀI TRƯỜNG HỌC, PHÁP LÝ 2026, BẢO MẬT & 12 CỔNG KIỂM THỬ NGHIỆM THU (FULL CONFIG A — 1 CAMERA)

> **Nguyên tắc Thực chiến:** Tài liệu này khóa chặt **7 Quy chuẩn Bắt buộc** và **Bộ 12 Cổng Kiểm thử Nghiệm thu (`TC-01`–`TC-12`)** áp dụng cho **ChildWatch Full Config A (1 Camera chủ lực @ 12 FPS trên NVIDIA Jetson Orin Nano 8GB Super 25W)**.

---

## 1. Bắt buộc #1 — Camera IP, RTSP, NTP, Chống Phá hoại (`Tamper`) & UPS Đồng bộ 3 Mắt xích

Hệ thống tương thích với camera IP chuẩn H.264/RTSP phổ biến tại trường học, yêu cầu **6 thiết lập hạ tầng**:

1. **`MediaMTX RTSP Proxy` (Đúng 1 Phiên RTSP vào Camera/NVR gốc):** Chống quá tải đầu ghi/camera cũ chỉ hỗ trợ ít kết nối đồng thời.
2. **Tắt `Smart Codec` (`H.264+ / H.265+`), Khóa `GOP = 1 – 2 giây` (`12 – 24` frame):** Giữ chuẩn `H.264`, tốc độ khung hình cố định `12 FPS` (tắt `Auto FPS`) để ghi đầy đủ ngữ cảnh clip bằng chứng (15 giây: 8s trước + 7s sau với xô xát/dồn góc; 6 giây với loại khác).
3. **Bật `WDR` chống ngược sáng & Lắp cao `2.8 – 4.2 m` (góc chúc `15° – 30°`):** Đạt mật độ điểm ảnh mục tiêu `≥ 40–60 PPM` cho vùng nhận diện hành vi; vẽ vùng loại trừ (`Exclusion Mask`) cho gương phản chiếu, đường xe ngoài cổng, màn hình TV.
4. **Mạng LAN Gigabit + Lưu trữ `SSD M.2 NVMe` + Đồng bộ giờ `NTP ≤ 100 ms` & Pin RTC:** Cấm chạy OS/DB/clip trên thẻ `microSD`; đồng bộ `NTP` (`chrony`) giữa Camera – Jetson – Máy trực và gắn **Pin RTC** để giữ giờ chuẩn khi mất mạng.
5. **Chống Che / Xoay Lệch Camera (`Tamper Detection ≤ 60 giây`):** Phát hiện mất luồng RTSP, che ống kính, đứng hình hoặc lệch góc nhìn trong `≤ 60 giây` và gửi cảnh báo kỹ thuật riêng tới quản trị — tuyệt đối không trộn vào luồng cảnh báo bạo lực.
6. **UPS Đồng bộ 3 Mắt xích (`1000VA`, đạt `≥ 30 phút`):** Nuôi đồng thời **(1) Jetson Orin Nano (~25W) + (2) Switch PoE cấp điện Camera + (3) Router/Access Point nội bộ** (tổng tải ~60–70W). Đảm bảo tự khởi động lại khi có điện.

---

## 2. Bắt buộc #2 — Hiệu chuẩn Hình học (`Homography` vs `Torso-Scale`) & Chế độ Lớp học Đông

1. **Vùng Sàn Phẳng (`≤ 12–15 Mét`) — Homography 4 Điểm:** Chấm 4 góc theo chiều kim đồng hồ từ trái trên, nhập kích thước thực tế (mét) để chuẩn hóa khoảng cách mặt sàn.
2. **Vùng Dốc Bậc Cầu Thang 3D (`Staircase Sloped Zone`):** Không áp Homography mặt phẳng lên bậc cầu thang; dùng **Tỷ lệ Chiều cao Thân (`Torso-Scale`)** kết hợp nhánh thị giác Tầng 2B.
3. **Lớp học Đông (nếu triển khai):** Tắt Homography mặt sàn, dùng `Torso-Scale`; cổng đạt yêu cầu tỷ lệ nhận diện tư thế hàng cuối `≥ 80%`.

---

## 3. Bắt buộc #3 — Dữ liệu, Kiểm soát Bản quyền Dataset (Nhóm A/B) & Chống Rò rỉ

### 3.1. Chống Rò rỉ & Mục tiêu Dữ liệu Nghiệm thu Độc lập
* **Chống rò rỉ dữ liệu tuyệt đối (`0% Data Leakage`):** Tách tập theo nguồn (`source_stem`), kiểm tra tự động bằng **SHA-256 + `pHash/dHash`** để xác nhận `0%` trùng lặp giữa `train / val / locked_test`.
* **Mục tiêu cỡ mẫu nghiệm thu sản phẩm độc lập (ngoài miền):** Tối thiểu `≥ 100` ca xô xát/bắt nạt độc lập, `≥ 100` ca té ngã, `≥ 300` mẫu âm khó và `≥ 8–10 giờ` video giờ ra chơi thực tế liên tục.
* **Kiểm tra công bằng (`Fairness`):** Báo cáo Recall theo ánh sáng (`đủ / ngược sáng / yếu`), mật độ và che khuất; chênh lệch giữa các nhóm mục tiêu `≤ 10 điểm %`.
* **An toàn diễn tập (`Zero-Injury Rule`):** Cấm đấm/đá chạm lực thật, cấm tự diễn ngã trên nền cứng, không cho trẻ em diễn; cảnh ngã thử nghiệm phải dùng nệm bảo hộ dày `≥ 10–15 cm`.

### 3.2. Phân loại Bản quyền Dataset Bắt buộc (Nhóm A Thương mại vs Nhóm B Chỉ Nghiên cứu)

| Phân nhóm | Dataset | Giấy phép & Lưu ý Pháp lý | Quy tắc Sử dụng |
| :--- | :--- | :--- | :--- |
| **Nhóm A — Được dùng cho Bản Thương mại** *(sau xác nhận & ghi công)* | • **Dữ liệu tự quay có văn bản đồng thuận**<br>• **`CAUCAFall`**<br>• **`GMDCSA-24`** | • Theo hợp đồng đồng thuận<br>• `CC BY 4.0` (ghi công tác giả)<br>• Dữ liệu gốc Zenodo `CC BY 4.0` (repo code `MIT`) | Dùng để huấn luyện và tinh chỉnh **bản phát hành thương mại**; chỉ giữ nguồn có chứng từ giấy phép sạch 100%. |
| **Nhóm B — CHỈ dùng cho R&D / Mẫu thử Nghiên cứu** | • **`RWF-2000`**<br>• **`RLVS`** / **`Surv-Fight`** / **`UniDataPro`**<br>• **`AIRTLab`**<br>• **`URFall`** & **`Le2i`** | • Phi thương mại / nguồn YouTube / giới hạn học thuật | Hợp lệ trong giai đoạn R&D/đồ án; **BẮT BUỘC LOẠI BỎ và huấn luyện lại trước khi đóng gói bán thương mại** trừ khi có văn bản cấp phép riêng. |

---

## 4. Bắt buộc #4 — Kiểm chứng Loại trừ & Vòng Học Bổ Sung An Toàn

* **Lọc nhãn nghiêm ngặt:** Chỉ dùng phản hồi đã kết luận hợp lệ (`confirmed_violence`, `playful`, `false_positive`) có đủ quyền học và clip hợp lệ; loại bỏ trạng thái chỉ bấm *"Đã nhận"*, *"Chưa chắc"*, phiếu vùng cấm, phiếu té ngã, phiếu thủ công, video mẫu và mẫu hết hạn.
* **Tách ngày học & đối chiếu:** Không trộn cùng ngày giữa tập học và tập đối chiếu; giữ nguyên mô hình gốc ban đầu.
* **Chạy thử im lặng 7 ngày & Quản trị duyệt:** Bản gợi ý ưu tiên phiếu vàng phải qua ít nhất 7 ngày đối chiếu có cải thiện, không tăng bỏ sót, không tăng báo nhầm và được quản trị phê duyệt mới áp dụng.
* **Quay lui tức thì:** Luôn giữ bản mặc định ban đầu và tối đa hai bản đã duyệt gần nhất để quay lui khi cần.

---

## 5. Bắt buộc #5 — Quy trình Trực ban, 3 Mức Cảnh báo, SLA & Chạy thử Im lặng 14 Ngày

1. **Tách 3 Mức Đánh giá:**
   * **`RED_CONFIRMED`:** Đẩy ngay qua **Fast-Path (`≤ 3.0 s`)** trên WebSocket `/ws/live` và **ntfy nội bộ qua HTTPS LAN** (chỉ văn bản trung lập *"Cần xác minh"* + liên kết mở phiếu; 3 ảnh mờ mặt `< 150 KB` xem bên trong phiếu đã xác thực). Clip MP4 (15s với xô xát/dồn góc, 6s với loại khác) nén bất đồng bộ ở tiến trình nền.
   * **`YELLOW_REVIEW` (Cần duyệt — không còi):** Trần hàng chờ `15 mục/ngày`.
   * **`NORMAL / PLAY_VETOED`:** Không gửi cảnh báo.
2. **SLA Phản hồi & Leo thang (Escalation):**
   * **`RED_CONFIRMED`:** Giám thị bấm **`[Đã nhận]`** trong **`60 giây`**; quá hạn hệ thống tự nhắc người trực chính và chuyển người dự phòng.
   * **`YELLOW_REVIEW`:** Hạn duyệt **`24 giờ`**; tồn đọng `≥ 7 ngày` tổng hợp vào báo cáo Ban giám hiệu (không kèm hình).
   * Có nút **`[Báo bỏ sót]`**, hỗ trợ **`[Chưa chắc]`**, duyệt độc lập khi người xử lý có liên quan, và báo cáo cuối ngày không kèm hình.
3. **Chạy thử Im lặng (`Shadow Mode` 14 Ngày học):**
   * Trước khi bật cảnh báo chính thức tại trường, hệ thống bắt buộc chạy im lặng **14 ngày học hợp lệ** (mỗi ngày ≥ 1 giờ có hình, tối đa 8 báo đỏ nhầm, không còn phiếu chờ/bỏ sót theo tiêu chí) và có **phê duyệt bằng văn bản của nhà trường**.

---

## 6. Bắt buộc #6 — Bảo mật Hệ thống, Offline 24h & Giám sát "Còn sống"

| Lớp Bảo vệ | Quy chuẩn Kỹ thuật Bắt buộc |
| :--- | :--- |
| **Mã hóa Truyền tải** | **`TLS 1.2 / 1.3`** nội bộ qua Nginx (cổng `443` cho Web/WSS, cổng `8443` cho ntfy, chứng thư CA trường có IP LAN trong SAN); giữ `8000`, `8090`, `8554` trên loopback; `Cache-Control: no-store` cho API/media. |
| **Mã hóa Lưu trữ & Offline** | Phân vùng runtime trên NVMe mã hóa ổ đĩa (`LUKS` / `AES-256` tại trường); hàng đợi SQLite ngoại tuyến chịu tải **`≥ 24 giờ`** khi mất đường gửi, tự gửi bù đúng thứ tự. |
| **Phân quyền & Truy vết** | **`RBAC`** (`admin`, `operator`, `board` + quyền riêng `camera_access`, `clear_live`) kèm **TOTP MFA** cho quản trị; **`Audit Log` chuỗi băm** ghi lại mọi thao tác truy cập/xem riêng/sửa quyền/kết luận. |
| **Cập nhật & Chuỗi cung ứng** | Bản phát hành qua **`stage_release.py`** có chữ ký số, kiểm tra `SHA-256`, chống hạ cấp (chỉ quay lui khi có `authorized_rollback_from`), kiểm kê giấy phép và chặn lỗ hổng **`CVSS ≥ 7.0`** chưa vá. |
| **Giám sát "Còn sống"** | **`Heartbeat` mỗi `30 giây`** kèm công cụ giám sát độc lập (`watch_camera.py`); mất liên lạc **`> 2 phút`** báo kỹ thuật. |

---

## 7. Bắt buộc #7 — Pháp lý AI & Dữ liệu 2026, Mờ Mặt Kép & Bản quyền Phần mềm

### 7.1. Rà soát Pháp lý 2026 Trước khi Đưa Vào Trường Thật (Kể cả Chạy thử Im lặng)
* **Luật Bảo vệ dữ liệu cá nhân số `91/2025/QH15` (hiệu lực `01/01/2026`), Nghị định `13/2023/NĐ-CP` & Luật Trẻ em:**
  1. Có biển báo khu vực giám sát, hồ sơ Đánh giá tác động xử lý dữ liệu cá nhân (DPIA) và đồng thuận hợp pháp của nhà trường/phụ huynh; tách riêng đồng thuận giám sát và đồng thuận dùng dữ liệu học bổ sung.
  2. **Tắt Mặc định Thu âm (`audio_enabled=false`)**, **Tắt tuyệt đối kênh vũ khí (`weapon_W=false`)**, **Không Nhận diện Danh tính**, **Xử lý `100% On-Premise`**.
* **Quyết định `33/2026/QĐ-TTg` (Danh mục Hệ thống AI Rủi ro cao):**
  * Tham vấn pháp lý trước triển khai thực tế; giữ nghiêm vai trò **công cụ hỗ trợ xác minh trung lập**, con người đưa ra kết luận cuối cùng.
* **Ẩn danh hóa & Hủy Dữ liệu Tự động:**
  * **Mờ mặt Kép (`YuNet MIT ∪ Pose Head Box`)** fail-closed, mục tiêu che kín `≥ 95%` khuôn mặt trên mọi bằng chứng lưu trữ (3 keyframes, clip MP4, `sample_images`), `/api/v1/camera/snapshot` và luồng mặc định. Ngoại lệ xem trực tiếp rõ mặt gồm: (1) phiên riêng `/ws/private` cho admin có `camera_access + clear_live` xác thực lại mật khẩu + TOTP qua HTTPS nội bộ (tối đa 5 phút), và (2) công tắc Live MJPEG toàn cục `POST /api/v1/stream/privacy` do `admin` có `camera_access` điều khiển (mặc định bật che mặt, chặn `403` với `operator`/`board`, ghi đầy đủ nhật ký `audit`); không lưu hay tải bản gốc.
  * **`Auto-Purge 30 ngày`** tự động xóa vĩnh viễn sự kiện, ảnh, clip và mẫu học quá hạn.

### 7.2. Ma trận Bản quyền Mã nguồn & Trọng số Pretrained (`R&D` vs `Thương mại`)

| Khối Mô hình | Giai đoạn R&D / Bàn thử hiện tại | Bản Đóng gói Thương mại Sạch 100% Bản quyền |
| :--- | :--- | :--- |
| **Tầng 1 — Pose 16:9** | `YOLO26s-pose` (`AGPL-3.0`) | **`RTMO-s`** (`Apache-2.0`) hoặc mua **Ultralytics Enterprise Commercial License**. |
| **Bộ Mờ mặt Kép** | **`YuNet` (OpenCV Zoo — cả code & weights `MIT`)** | Đã sạch thương mại 100%. |
| **Tầng 2A — Đồ thị 2 người** | `DyadGCN-Lite` (tự thiết kế & huấn luyện) | Sạch thương mại khi huấn luyện 100% trên **Dataset Nhóm A**. |
| **Tầng 2B — Video 3D** | `VideoMAE-v2-Small` *(code `MIT`, **weights Hugging Face là `CC-BY-NC-4.0` phi thương mại**)* | Chuyển sang backbone thương mại (`MoViNet` `Apache-2.0` / `Swin3D-T`) kèm đo lại, hoặc xin cấp phép thương mại từ OpenGVLab. |

---

## 8. Bộ 12 Cổng Kiểm thử Nghiệm thu Kỹ thuật (`TC-01` – `TC-12`)

| Mã TC | Hạng mục Kiểm thử | Kịch bản Thực thi Chuẩn (Full Config A — 1 Camera) | Ngưỡng Đạt Bắt buộc |
| :-: | :--- | :--- | :--- |
| **`TC-01`** | **Tải 1 camera ổn định** | Chạy `1 cam @ 12 FPS` (`1 FPS` khi vắng) qua `MediaMTX + NVDEC` | Giữ đúng `12 FPS` khi hoạt động; 0% vỡ hình DPB; RAM `< 5.5 GB` (dư `> 30%`); 0 rớt phiên RTSP |
| **`TC-02`** | **Độ trễ End-to-End & Clip** | Đo 100 sự kiện trên Jetson từ mốc kích hoạt trên nguồn tới khi thông báo xuất hiện trên thiết bị nhận qua LAN (`ntfy`), và thời gian nén clip MP4 | Fast-Path `p95 ≤ 3.0 s`; 3 ảnh mờ mặt `< 150 KB`; clip MP4 đủ ngữ cảnh (15s với bạo lực, 6s với loại khác) gắn đúng `event_id` |
| **`TC-03`** | **Soak Test Độ bền 24/7** | Chạy liên tục **`24–72 giờ`** (bàn thử/MVP) / **`168 giờ`** (sản phẩm) ở `25W` | Rò rỉ RAM `≤ 2%`; suy giảm FPS `≤ 5%`; nhiệt độ SoC `< 80°C`; 0 crash |
| **`TC-04`** | **Offline Store-and-Forward 24h** | Ngắt đường gửi `24 giờ` trong khi camera vẫn chạy, sau đó nối lại | Lưu 100% sự kiện vào SQLite; tự gửi bù đúng thứ tự (`≥ 99%`), không gửi trùng, không gửi bù phiếu đã nhận |
| **`TC-05`** | **Mất điện, UPS & Tự phục hồi** | Rút điện lưới test **UPS `1000VA` đồng bộ 3 mắt xích** `≥ 30 phút`; test tắt đột ngột + watchdog | Cả 3 mắt xích hoạt động `≥ 30 phút`; 0 mất phiếu đã ghi; tự khôi phục `≤ 60 s` |
| **`TC-06`** | **Heartbeat & Tamper Detection** | Ngắt máy/mạng; che hoặc xoay camera `15°–30°`; ngắt RTSP | Báo mất `Heartbeat ≤ 2 phút`; báo `Tamper ≤ 60 s`; tự nối RTSP `≤ 5 s` khi nguồn trở lại |
| **`TC-07`** | **Ẩn danh Mờ mặt Kép** | Rà soát thủ công `500` khung hình từ ảnh và clip thực địa (gồm người ở xa, mặt nghiêng) | Tỷ lệ khuôn mặt được che mờ kín **`≥ 95%`**; `0%` lộ ảnh gốc khi detector lỗi (fail-closed) |
| **`TC-08`** | **Bảo mật & Phát hành** | Kiểm tra TLS nội bộ, phân quyền `RBAC + TOTP`, xem riêng `/ws/private`, tháo ổ thử đọc (`AES-256`), `stage_release.py` chặn gói giả/hạ cấp, `Audit Log` | Chặn 100% truy cập trái quyền và gói không hợp lệ; ổ mã hóa không đọc được ngoài thiết bị; `Audit Log` toàn vẹn |
| **`TC-09`** | **Đánh giá Offline & `0%` Data Leak** | Kiểm tra SHA-256/pHash tách tập; chấm trên tập độc lập đủ 2 lớp và parity ONNX vs PyTorch | `0%` trùng lặp giữa tập; mục tiêu Recall `≥ 85%`, F1 `≥ 90%`, lọc đùa `≥ 88%`, `Fairness gap ≤ 10 điểm %`; sai số ONNX `< 0.01` xác suất, `< 2 px` tọa độ |
| **`TC-10`** | **Điều kiện Khó Hiện trường** | Kiểm tra ngược sáng (`WDR`), che khuất `30–50%`, bậc cầu thang (`Torso-Scale`), lớp học đông và phân biệt té ngã vs ngồi buộc dây giày | Cầu thang không báo sai do Homography; lớp học đông Pose hàng cuối `≥ 80%`; tách rõ té ngã và ngồi cúi |
| **`TC-11`** | **Chạy thử Im lặng 14 Ngày** | Vận hành `14 ngày học` chế độ im lặng tại trường sau khi hoàn tất pháp lý và `TC-01`–`TC-10` | Tối đa `8` báo đỏ giả trong 14 ngày (`≤ 0.6/ngày`); phân tích đủ ca bỏ sót; có phê duyệt văn bản trước khi bật cảnh báo thật |
| **`TC-12`** | **Xác nhận TensorRT FP16 trên Jetson** | Chạy `02_build_trt_engines.sh --check`, `verify_jetson_live.sh` và `tegrastats` trên **Jetson Orin Nano 8GB Super (`25W`)** | 4/4 mô hình (`pose_672x384`, `dyadgcn_lite`, `videomae_v2_small`, `yunet_mit`) có mặt trong `verified_trt_fp16` với `fp16_layers > 0`, `successful_runs > 0`, `errors = 0`; `12 FPS`, RAM `< 5.5 GB`, SoC `< 80°C` |
