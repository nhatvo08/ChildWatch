# QUY CHUẨN BẮT BUỘC ĐỂ ĐẠT KPI THẬT NGOÀI TRƯỜNG HỌC, PHÁP LÝ 2026, BẢO MẬT & 12 CỔNG KIỂM THỬ NGHIỆM THU (PHIÊN BẢN v2.0)

> **Nguyên tắc Thực chiến:** Một mô hình AI dù mạnh đến đâu cũng sẽ báo giả liên tục, mất dữ liệu khi cúp điện hoặc vi phạm pháp lý nếu lắp sai góc camera, bỏ quên lệch góc làm hỏng phép chiếu, huấn luyện trên dataset sai bản quyền hay thiếu quy trình chạy thử tắt còi. Tài liệu này khóa chặt **7 Quy chuẩn Bắt buộc** và **Bộ 12 Cổng Kiểm thử Nghiệm thu (`TC-01`–`TC-12`)** áp dụng thống nhất cho cả **[Cấu hình A](./01_KE_HOACH_TONG_THE_CAU_HINH_A_JETSON_ORIN_NANO.md)** và **[Cấu hình B](./02_KE_HOACH_TONG_THE_CAU_HINH_B_R7000_VA_EDGE_SERVER.md)**.

---

## 1. Bắt buộc #1 — Camera IP, RTSP, NTP, Chống Phá hoại (`Tamper`) & UPS Đồng bộ 3 Mắt xích

Hệ thống tương thích với camera IP phổ biến tại trường học (Hikvision, Dahua, KBVision, Uniview, Imou/Ezviz chuẩn H.264), nhưng bắt buộc đạt **6 thiết lập hạ tầng**:

1. **`MediaMTX RTSP Proxy` (Đúng 1 Phiên RTSP vào Camera/NVR gốc):** Chống treo đầu ghi/camera cũ vốn chỉ hỗ trợ `2 – 4` kết nối đồng thời.
2. **Tắt `Smart Codec` (`H.264+ / H.265+`), Khóa `GOP = 1 – 2 giây` (`15 – 30` frame):** Giữ chuẩn `H.264 Main/High Profile`, `12 – 15 FPS` cố định (tắt `Auto FPS`) để `H264PacketRingBuffer` cắt đoạn clip bằng chứng 6s trọn vẹn không bị thiếu khung khóa `I-frame`.
3. **Bật `WDR` chống ngược sáng & Lắp cao `2.8 – 4.2 m` (góc chúc `15° – 30°`):** Kiểm tra mật độ điểm ảnh (**`≥ 40–60 PPM`** cho vùng nhận diện hành vi; **`≥ 100 PPM`**, cự ly `≤ 8–10 m` nếu bật Kênh W hung khí `≥ 40 px`). Vẽ vùng loại trừ (`Exclusion Mask`) cho đường xe ngoài cổng, gương phản chiếu, màn hình TV.
4. **Mạng LAN Gigabit + Lưu trữ `SSD M.2 NVMe` + Đồng bộ giờ `NTP ≤ 100 ms` & Pin RTC:** Cấm truyền gộp 4–10 luồng 1080p qua Wi-Fi dân dụng; cấm ghi DB/clip lên thẻ `microSD`; đồng bộ `NTP` giữa Camera – Edge Box – Máy trực và gắn **Pin RTC** cho thiết bị nhúng để dấu thời gian sự kiện luôn chính xác khi mất mạng.
5. **Chống Che / Xoay Lệch Camera (`Tamper Detection ≤ 60 giây`):** Ngay sau khi hiệu chuẩn 4 điểm gạch lát nền, lưu ảnh nền tham chiếu (`ORB keypoints` / histogram tĩnh). Nếu camera bị học sinh/gió đẩy lệch góc (làm hỏng ma trận `Homography`), bị che ống kính hoặc mất luồng RTSP `> 15–30 s`, hệ thống bắn cảnh báo kỹ thuật riêng tới quản trị — **tuyệt đối không trộn vào luồng cảnh báo bạo lực**.
6. **UPS Đồng bộ 3 Mắt xích (Định cỡ đúng tải thật để đạt `≥ 30 phút` kể cả sau 1–2 năm suy hao pin):** Bộ lưu điện phải nuôi đồng thời **(1) Máy chủ/Hộp AI + (2) Switch PoE cấp điện Camera + (3) Router/Access Point nội bộ**:
   * **Cấu hình A (`~60–70W` tổng tải 3 mắt xích):** Bắt buộc dùng **`UPS 1000VA`** (trụ thực tế `≥ 30–45 phút`).
   * **Cấu hình B (`~190–240W` tổng tải 3 mắt xích):** Bắt buộc dùng **`UPS 1500VA – 2000VA` (2–3 bình 12V 9Ah)** *(không dùng `UPS 1000VA` vì tải `~220W` chỉ trụ thực tế `~12–20 phút`, không đạt `TC-05`)*.
   * Sắp hết pin UPS phải đóng gói xong dữ liệu dở dang, ghi mốc giờ dừng và tắt an toàn; bật `BIOS Restore on AC Power Loss` để tự vận hành lại khi có điện.

---

## 2. Bắt buộc #2 — Hiệu chuẩn Hình học (`Homography Kalman` vs `Torso-Scale`) & Chế độ Lớp học Đông

1. **Vùng Sàn Phẳng (`≤ 15 Mét`) — Homography Gạch Lát Nền + `Kalman` + `Jump-Clamp`:**
   * Đếm ô gạch vuông có sẵn (`40×40` / `50×50` / `60×60 cm`), chấm 4 góc và kiểm chứng lưới `1m × 1m` khớp thực tế.
   * Khóa tầm hiệu lực `Homography` ở **`≤ 15 mét`** (ngoài `15 m` tự chuyển sang `Torso-Scale`).
   * Neo điểm tiếp đất chống sai số khi nhảy rời sàn (`ground_y = max(ankle_y, hip_y + k * torso_h)`) và lọc mượt qua **`Kalman Filter 4 trạng thái`** $(X_m, Y_m, \dot{X}_m, \dot{Y}_m)$ trước khi tính `Co-Walking Veto`.
2. **Vùng Dốc Bậc Cầu Thang 3D (`Staircase Sloped Zone`):**
   * **Cấm áp Homography mặt phẳng lên bậc cầu thang** (chỉ áp trên mặt phẳng chiếu nghỉ đủ rộng). Trong đa giác dốc bậc thang, tự động dùng **Tỷ lệ Chiều cao Thân (`pair_torso_scale`)** kết hợp xác nhận thị giác Tầng 2B.
3. **Quy chuẩn Mở rộng cho Lớp học Đông (`40 – 50 Học sinh`, nếu trường yêu cầu):**
   * Trong lớp có nhiều bàn ghế che khuất chân, **tắt `Homography` mặt sàn** và chuyển sang `Torso-Scale` + `ROI RGB`.
   * **Cổng đạt bắt buộc trước khi triển khai lớp học:** Thử đặt camera đúng vị trí cao nhìn dọc lối đi với mật độ đông, đo tỷ lệ Pose tìm được người (đặc biệt hàng ghế cuối) phải đạt **`≥ 80%`** trung bình trên các khung hình. Nếu không đạt, buộc phải đổi vị trí, nâng độ phân giải hoặc **lắp 2 camera chéo góc** (không cố chấp dùng 1 camera góc hẹp độ phân giải thấp).

---

## 3. Bắt buộc #3 — Dữ liệu 2 Tầng, Kiểm soát Bản quyền Dataset (Nhóm A/B), Thống kê & An toàn Diễn tập

### 3.1. Quy mô Dữ liệu 2 Tầng & Tính Trung thực Thống kê (Chống Ảo tưởng Mẫu Nhỏ)
Một tập test chỉ `~20 clip/lớp` cho khoảng tin cậy 95% rất rộng (ví dụ `17/20 = 85%` nhưng CI 95% trải từ `62%` tới `97%`). Do đó tách rõ **2 tầng dữ liệu**:

| Giai đoạn | Khối lượng Tự quay (Mỗi clip `6s`: `1.5s trước + 1.5s tương tác + 3.0s hậu`) | Tập Kiểm thử Độc lập (`Actor & Corridor Disjoint`, `0% Data Leakage`) | Mục đích Sử dụng |
| :--- | :--- | :--- | :--- |
| **Tầng 1 — MVP Pilot (Tuần 6–10)** | **`400 – 500 clip` đối xứng** (`80–100` bộ × 5 lớp: bình thường, đùa giỡn, đánh thật, ép góc/vây, ngã vs buộc dây giày; `12–16` tình nguyện viên, `3–4` buổi quay) | `~100 clip` đối xứng từ diễn viên & hành lang khác | Sàng lọc nhanh kiến trúc, chạy **Ablation Study**, chuẩn bị chạy thử `Shadow Mode`. |
| **Tầng 2 — Nghiệm thu Sản phẩm / Mở rộng** | Bổ sung theo lỗi từ `Shadow Mode` + nguồn **Nhóm A hợp pháp** | Tối thiểu **`≥ 100` ca xô xát/bắt nạt độc lập + `≥ 100` ca ngã + `≥ 300` mẫu âm khó + `≥ 8–10 giờ` video giờ ra chơi thực tế liên tục** (`≥ 8` người mới, `≥ 1` trường/khu mới) | Nghiệm thu KPI thống kê đáng tin cậy (CI 95% hẹp) và kiểm chứng báo giả theo giờ. |
| **Mô-đun Tùy chọn — Dữ liệu Kênh W Hung khí** *(chỉ khi trường yêu cầu bật trên Cấu hình B)* | Tự quay an toàn **`≥ 150–200` mẫu mô hình giả** (`dao nhựa/cao su, gậy xốp`) + **`≥ 200` mẫu vật dễ nhầm** (`điện thoại, thước kẻ, chai nước, ô/dù`) ở cự ly `3–10 m` | Tách độc lập `Actor & Corridor Disjoint` tối thiểu `≥ 60` mẫu dương tính + `≥ 80` mẫu vật dễ nhầm | Đánh giá Ablation Mốc `A5` và nghiệm thu `TC-10` (`mAP@0.5 ≥ 0.80` ở `≤ 10 m`). |

### 3.2. Kiểm soát Chất lượng Gán nhãn, Chống Rò rỉ & Bù Lệch Miền
* **Đồng thuận gán nhãn:** Mọi đoạn mơ hồ do **2 người gán độc lập**, đo hệ số đồng thuận **`Cohen's κ ≥ 0.80`**; mẫu bất đồng do trưởng nhóm phân xử.
* **Chống rò rỉ dữ liệu tuyệt đối (`0% Data Leakage`):** Tách tập theo **nhóm người + buổi quay + hành lang (`Group Split`)**, chạy kiểm tra tự động bằng **`pHash / dHash`** trên ảnh nền và metadata để xác nhận `0%` trùng lặp giữa Train/Val/Test.
* **Kiểm tra công bằng (`Fairness`):** Báo cáo Recall tách theo điều kiện ánh sáng (`đủ / ngược sáng / yếu`), mật độ (`thưa / vừa / đông`) và che khuất; chênh lệch giữa các nhóm mục tiêu **`≤ 10 điểm %`**.
* **Bù "Diễn xuất Chậm" (Acted Domain Gap):** Áp dụng **`Temporal Speed Warping (1.15× – 1.45×)`** lên pha vung tay clip tự diễn; đóng băng thân mạng `VideoMAE-v2-Small` vòng đầu (chỉ học đầu Attentive Pooling hoặc `LoRA r=4` với `Dropout 0.3`) trên ROI RGB tự nhiên `+25%` biên.
* **Quy định An toàn Thân thể Tuyệt đối (`Zero-Injury Rule`):** Cấm đấm/đá chạm lực thật vùng đầu–cổ, cấm tự diễn ngã trên bậc bê tông cứng, **không cho trẻ em diễn**. Mọi cảnh ngã bắt buộc dùng **nệm bảo hộ thể thao dày `≥ 10–15 cm`** đặt trên sàn phẳng.

### 3.3. Phân loại Bản quyền Dataset Bắt buộc (Nhóm A Thương mại vs Nhóm B Chỉ Nghiên cứu)

| Phân nhóm | Dataset | Giấy phép & Lưu ý Pháp lý | Quy tắc Sử dụng |
| :--- | :--- | :--- | :--- |
| **Nhóm A — Được dùng cho Bản Thương mại** *(sau xác nhận & ghi công)* | • **Dữ liệu tự quay có văn bản đồng thuận** *(gồm cả bộ mô phỏng Kênh W an toàn nếu bật)*<br>• **`CAUCAFall`** (ngã 1 cam, có che khuất/tối)<br>• **`GMDCSA-24`** (ngã đa bối cảnh) | • Theo hợp đồng đồng thuận<br>• `CC BY 4.0` (ghi công tác giả)<br>• Dữ liệu gốc Zenodo `CC BY 4.0` (repo code GitHub kèm theo `MIT` — ghi công) | Dùng để huấn luyện và tinh chỉnh **bản phát hành thương mại**; chỉ giữ nguồn có chứng từ giấy phép thương mại sạch 100%. |
| **Nhóm B — CHỈ dùng cho R&D / Mẫu thử Nghiên cứu** | • **`RWF-2000`** (2.000 đoạn CCTV)<br>• **`SCVD` / `RLVS`** (nguồn YouTube)<br>• **`UBI-Fights`** (1.000 video, 80h)<br>• **`AIRTLab`** (350 đoạn, có ôm/vỗ tay)<br>• **`URFall`** & **`Le2i`** (ngã) | • **Phi thương mại**<br>• Bản quyền thuộc tác giả gốc YouTube<br>• **Academic / Research Use Only** (Socia Lab, nguồn YouTube)<br>• Giới hạn nghiên cứu học thuật *(giấy phép `CC BY` của bài báo không tự động cấp quyền thương mại cho bộ video thô trừ khi có văn bản tác giả)*<br>• `CC BY-NC-SA 4.0 / 3.0` (Phi thương mại) | Hợp lệ trong giai đoạn R&D/đồ án mở; **BẮT BUỘC LOẠI BỎ và huấn luyện lại trước khi đóng gói bán thương mại** (trừ trường hợp có văn bản cấp phép thương mại riêng từ chủ sở hữu). |

---

## 4. Bắt buộc #4 — Kiểm chứng Loại trừ (`Ablation Study`) & Vòng Học lại An toàn

### 4.1. Quy tắc Cắt gọn `Ablation Study`
Không mặc định nuôi song song nhiều mô hình khi chưa chứng minh bằng số liệu trên cùng tập `Locked Test`:
1. Đối chiếu định lượng: *(A1)* Chỉ `DyadGCN-Lite + Co-Walking Veto` vs *(A2)* Chỉ `VideoMAE-v2-Small` vs *(A3)* Kết hợp `2A + 2B` vs *(A4)* ROI tự nhiên vs bôi đen nền và `Small` vs `Base` vs *(A5)* Kênh W hung khí (nếu bật).
2. Nếu nhánh đơn đạt sát bản kết hợp (chênh `< 1.0%` F1 và tương đương tỷ lệ lọc đánh giỡn), cho phép tắt nhánh thừa để giảm tải bảo trì.

### 4.2. Quy trình Học lại An toàn (Chống "Học Hư" & Quên Thảm họa)
* **Cấp 1 (Hàng tuần — Rủi ro thấp):** Tinh chỉnh ngưỡng theo từng hành lang và khung giờ (giờ học vs giờ ra chơi) từ phản hồi 1 chạm.
* **Cấp 2 (Định kỳ 1–3 tháng hoặc khi Drift — Chỉ tinh chỉnh lớp phân loại cuối / LoRA):**
  1. **Lọc nhãn nghiêm ngặt:** Chỉ lấy mẫu có 1 trong 3 nhãn tường minh (`Xô xát/Bắt nạt thật` hoặc `Đùa giỡn/Bình thường`); **loại bỏ** trạng thái chỉ bấm *"Đã xem/Đã nhận"*, nhãn *"Không chắc"* và mục quá hạn chưa duyệt.
  2. **Trộn Tập Neo (Anchor Set):** Pha trộn mẫu phản hồi mới với tập neo cố định từ dữ liệu có đồng thuận để chống lệch phân phối.
  3. **Qua Cổng Bộ Vàng (Golden Set):** Bản mới chỉ được đề xuất khi **Recall trên Bộ Vàng không giảm quá `1.0 điểm %`** và **tỷ lệ báo nhầm không tăng**.
  4. **Chạy ngầm `Shadow Mode 7 ngày` & Quản trị Duyệt:** Bản mới chạy song song không phát còi 7 ngày; quản trị xem bảng so sánh số liệu (không xem hình) và **phê duyệt mới kích hoạt**.
  5. **Quay lui & Đổi Backbone:** Luôn giữ **2 bản trước** để `Rollback` tức thì; khi nâng cấp phần thân (backbone) mô hình phải phát hành kèm **Bộ Vàng mới + Tập Neo mới** và quay lui đồng bộ cả gói.

---

## 5. Bắt buộc #5 — Quy trình Tác chiến Trực ban, 3 Mức Cảnh báo, SLA & Chạy thử Tắt còi 14 Ngày

1. **Tách 3 Mức Đánh giá (Chống quá tải trực ban & chống bỏ lọt ca lấp lửng):**
   * **`RED_CRITICAL` / `RED_CONFIRMED`:** Gửi ngay qua **Fast-Path (`≤ 3.0 s`, `< 150 KB`)** tới điện thoại giám thị đi tuần (`WebApp PWA Push / Bot nội bộ qua Wi-Fi trường`) kèm **vị trí chính xác + nhãn trung lập *"Cần giáo viên xác minh"* + 2–3 ảnh mờ mặt kép**. Clip MP4 đầy đủ đính kèm bất đồng bộ sau đó.
   * **`YELLOW_REVIEW` (Cần duyệt — không còi):** Nhận các ca mơ hồ hoặc điểm cao 1 lần chưa đạt `RED`. **Trần hàng chờ `10 – 15 mục/ngày/cụm`** (ưu tiên điểm cao; ca điểm rất cao không tính vào trần; số mục loại ghi trong báo cáo ngày).
   * **`NORMAL / PLAY_VETOED`:** Không gửi, không lưu clip.
2. **SLA Phản hồi & Cơ chế Leo thang (Escalation):**
   * **`RED`:** Giám thị bấm **`[Đã nhận]`** trong **`60 giây`**; quá hạn hệ thống tự nhắc lại và **chuyển lên người trực dự phòng / trực tổng**.
   * **`YELLOW_REVIEW`:** **Hạn duyệt `24 giờ`** kể từ lúc nhận (quá hạn gắn cờ `Quá hạn` và chuyển người dự phòng); **tồn đọng `≥ 7 ngày` chưa duyệt** tự động gửi báo cáo số lượng (không kèm hình) lên Ban giám hiệu.
   * **4 nút tác vụ rõ ràng:** `[Xô xát / Bắt nạt thật]`, `[Đùa giỡn / Bình thường]`, `[Không chắc]`, và nút **`[Báo bỏ sót]`** cho các ca thực tế hệ thống không bắt được.
   * **Báo cáo cuối ngày tự động (không kèm hình):** Số cảnh báo Đỏ, số xác nhận thật, số báo nhầm, số tồn duyệt, thời gian mất cam/mất điện, nhiệt độ, phiên bản mô hình.
3. **Bắt buộc Chạy thử Tắt còi (`Shadow Mode` 14 Ngày học):**
   * Trước khi phát còi/cảnh báo chính thức, hệ thống phải chạy **14 ngày học không phát còi** (giám thị làm việc bình thường, quản trị gắn nhãn hằng ngày và đối chiếu sổ sự việc của trường).
   * Chỉ bật cảnh báo chính thức sau khi đạt ngưỡng báo nhầm mục tiêu và có **đồng ý bằng văn bản của Ban giám hiệu / Quản trị**.

---

## 6. Bắt buộc #6 — Bảo mật Hệ thống Tầng Sâu, Offline 24h & Giám sát "Còn sống"

| Lớp Bảo vệ | Quy chuẩn Kỹ thuật Bắt buộc |
| :--- | :--- |
| **Mã hóa Truyền tải** | **`TLS 1.3`** (tối thiểu 1.2) + xác thực hai chiều **`mTLS`** giữa Edge Box, máy trực và Dashboard trung tâm; không mở cổng RTSP ra Internet; header **`Cache-Control: no-store`** chặn tải/lưu tạm clip trên thiết bị cá nhân. |
| **Mã hóa Lưu trữ & Offline** | Mã hóa toàn bộ phân vùng clip/DB bằng **`AES-256`** (`LUKS` + `SQLCipher`); hàng đợi **`Offline Store-and-Forward` đủ lưu tối thiểu `24 giờ`** khi mất mạng, tự đồng bộ bù đúng thứ tự thời gian. |
| **Phân quyền & Truy vết** | **`RBAC`** theo khu vực/tầng trực (trực ban chỉ xem đúng cụm được giao; người có liên quan sự việc không là người duy nhất duyệt) + xác thực mạnh (`MFA` cho quản trị); **`Audit Log` bất biến (append-only hash chain `≥ 12 tháng`)** ghi mọi lượt xem/gán nhãn/đổi cấu hình. |
| **Cập nhật & Chuỗi cung ứng** | Mọi bản cập nhật phần mềm/mô hình bắt buộc qua **`Signed OTA` (chữ ký số Ed25519/RSA + chống hạ cấp Anti-Rollback)**; sinh **`SBOM`** và chặn phát hành nếu tồn tại lỗ hổng **`CVSS ≥ 7.0`** chưa vá. |
| **Giám sát "Còn sống"** | **`Heartbeat` mỗi `30 giây`** (kèm trạng thái cam, nhiệt độ, RAM/SSD, UPS); mất tín hiệu **`> 2 phút`** tự động gửi cảnh báo tới quản trị viên. |

---

## 7. Bắt buộc #7 — Pháp lý AI & Dữ liệu 2026, Mờ Mặt Kép & Bản quyền Phần mềm

### 7.1. Rà soát Pháp lý 2026 Bắt buộc Trước khi Đưa Vào Trường Thật (Kể cả Chạy thử Tắt còi)
* **Luật Bảo vệ dữ liệu cá nhân số `91/2025/QH15` (hiệu lực `01/01/2026`) & Luật Trẻ em:**
  1. Sự im lặng không được coi là đồng ý — phải có quy trình thông báo minh bạch, biển báo khu vực giám sát rõ ràng, **hồ sơ Đánh giá tác động xử lý dữ liệu cá nhân (DPIA)** và sự đồng thuận hợp pháp của người đại diện trẻ em thông qua quy chế nhà trường.
  2. **Tắt Mặc định Thu âm (`Audio Off-by-Default`)**, **Không Nhận diện Khuôn mặt hay Dáng đi (`Zero Biometric ID`)**, **Xử lý `100% On-Premise`**.
* **Quyết định `33/2026/QĐ-TTg` (Danh mục 46 Hệ thống AI Rủi ro cao):**
  * Bắt buộc tham vấn luật sư trước triển khai để xác định hệ thống có thuộc nhóm *"AI giám sát, phân tích hành vi người học"* phải đánh giá sự phù hợp hay không.
  * Giữ nghiêm nguyên tắc **công cụ hỗ trợ xem lại trung lập (Decision Support)** — con người đưa ra nhận định cuối cùng, tuyệt đối không chấm điểm hành vi hay tự động kỷ luật học sinh.
* **Cơ chế Ẩn danh hóa & Hủy Dữ liệu Tự động:**
  * **Mờ mặt Kép (`YuNet OpenCV Zoo [MIT sạch thương mại]` / `SCRFD-500M [chỉ R&D]` `conf ≥ 0.15` ∪ `Elip Đầu–Vai +35% từ Pose` + quán tính `8 frame`)** đạt tỷ lệ che kín **`≥ 95%`** khuôn mặt (kể cả góc nghiêng/hậu cảnh) trước khi lưu SSD hoặc gửi ảnh Push.
  * **`Auto-Purge TTL 14 – 30 ngày`** tự động xóa vĩnh viễn toàn bộ clip bằng chứng **và cả kho đặc trưng học lại** (ghi rõ trong mẫu đồng thuận rằng ảnh hưởng tổng quát còn lại trong trọng số mô hình nếu có học lại).

### 7.2. Ma trận Bản quyền Trọn Bộ Mã nguồn & Trọng số Pretrained (`R&D` vs `Thương mại`)

Không chỉ kiểm tra giấy phép mã nguồn, bản đóng gói thương mại kín cho nhà trường **bắt buộc rà soát cả giấy phép trọng số (`Pretrained Weights`) của từng mô hình**:

| Khối Mô hình | Giai đoạn R&D / Đồ án mở | Bản Đóng gói Thương mại Sạch 100% Bản quyền |
| :--- | :--- | :--- |
| **Tầng 1 — Pose 16:9** | `YOLO26s-pose` (`AGPL-3.0`) | **`RTMO-s / RTMO-m`** (`OpenMMLab MMPose`, **`Apache-2.0`**) — không phải sửa Tầng 2–3 vì chung 17 khớp COCO — hoặc mua **Ultralytics Enterprise Commercial License**. |
| **Kênh W — Hung khí *(tùy chọn)*** | `YOLO26s-det` (`AGPL-3.0`) | **`D-FINE-s / RT-DETR`** (**`Apache-2.0`**) tự huấn luyện trên dữ liệu hợp pháp. |
| **Bộ Mờ mặt Kép** | `SCRFD-500M` *(code `MIT`, nhưng **weights InsightFace chỉ phi thương mại**)* | Chốt dùng **`YuNet` (OpenCV Zoo — cả code & weights đều `MIT`)**, hoặc mua giấy phép thương mại InsightFace. |
| **Tầng 2A — Đồ thị 2 người** | `DyadGCN-Lite` (tự thiết kế & huấn luyện) | Sạch thương mại 100% khi huấn luyện hoàn toàn trên **Dataset Nhóm A**. |
| **Tầng 2B — Video 3D** | `VideoMAE-v2-Small` *(code `MIT`, nhưng **weights Hugging Face là `CC-BY-NC-4.0` phi thương mại**)* | Chọn 1 trong 3 đường sạch trước khi bán: **(1)** Chỉ giữ nhánh `DyadGCN-Lite` thuần nếu Ablation đạt; **(2)** Chuyển sang backbone weights thương mại như **`MoViNet` (`Apache-2.0`)** hoặc **`Swin3D-T / MViTv2-S` (`torchvision BSD-3-Clause`, cần đánh giá thêm nguồn pretrain Kinetics)** kèm đo benchmark lại; hoặc **(3)** Xin cấp phép thương mại từ OpenGVLab. |

---

## 8. Bộ 12 Cổng Kiểm thử Nghiệm thu Kỹ thuật (`TC-01` – `TC-12`) & 4 Gate Rules

Hệ thống chỉ được nghiệm thu bàn giao khi thỏa mãn đồng thời **4 Gate Rules**:
1. **100% tiêu chí Pháp lý, Quyền riêng tư & Bảo mật (`TC-07`, `TC-08`, mục 7.1)** đạt tuyệt đối.
2. **100% tiêu chí Hiệu năng tải đỉnh, Độ trễ & Độ bền (`TC-01` – `TC-06`, `TC-12`)** đạt trên phần cứng đích.
3. **0% Rò rỉ dữ liệu (`TC-09`)** và vượt qua **14 ngày học `Shadow Mode` (`TC-11`)** có phê duyệt văn bản của Ban giám hiệu.
4. Bàn giao đầy đủ hồ sơ tối thiểu: *Tài liệu kiến trúc, Model Card, Dataset Datasheet & Giấy phép Nhóm A, Biên bản đo 12 TC (kèm log thô), DPIA & mẫu biển báo, SOP xử lý trực ban và báo cáo SBOM/CVE*.

| Mã TC | Hạng mục Kiểm thử | Kịch bản Thực thi Chuẩn | Ngưỡng Đạt Bắt buộc |
| :-: | :--- | :--- | :--- |
| **`TC-01`** | **Tải đỉnh 100% giờ ra chơi** | Bơm đồng thời `8 cam @ 12–15 FPS` (Cấu hình B) hoặc `3–4 cam @ 10–12 FPS` (Cấu hình A) toàn cảnh đông người qua `MediaMTX` | Giữ đúng FPS cam kết; 0% vỡ hình DPB; VRAM/RAM còn dư `> 30%`; 0 rớt phiên RTSP |
| **`TC-02`** | **Độ trễ End-to-End & Async Clip** | Định nghĩa `t = 0` (`onset`) là khung bắt đầu va chạm/áp sát vượt ngưỡng kích hoạt; chạy cửa sổ trượt chồng lấp (`3.0–3.2 s` chuẩn hóa theo thời gian thực bất kể `10/12/15 FPS`, `stride = 0.5 s`, có sẵn `1.5 s` tiền sự kiện) trên 100 sự kiện mô phỏng tới lúc ĐT giám thị nhận Push + ảnh mờ mặt, và lúc clip MP4 hoàn tất | Fast-Path `p95 ≤ 3.0 s` (chốt 2 cửa sổ ở `~2.5 s` + gửi ảnh `~0.3 s`); Clip MP4 đầy đủ trước/sau gắn đúng `event_id` trong `≤ 15 s` |
| **`TC-03`** | **Soak Test Độ bền 24/7** | Chạy liên tục **`72 giờ`** (MVP) / **`168 giờ`** (Sản phẩm) với luồng lặp giờ học – giờ ra chơi | Rò rỉ RAM/VRAM `≤ 2%`; suy giảm FPS `≤ 5%`; nhiệt độ GPU/SoC `< 80°C`; 0 crash |
| **`TC-04`** | **Offline Store-and-Forward 24h** | Ngắt mạng LAN/Wi-Fi nội bộ `24 giờ` trong khi tạo sự kiện liên tục, sau đó nối mạng lại | 100% sự kiện lưu mã hóa `AES-256` trên NVMe và tự gửi bù đúng thứ tự thời gian (`≥ 99%`) |
| **`TC-05`** | **Mất điện, UPS & Tự phục hồi** | Rút nguồn điện lưới test **UPS đồng bộ 3 mắt xích (`1000VA` cho Cấu hình A / `1500–2000VA` cho Cấu hình B)** trong `≥ 30 phút`; tiếp tục rút cạn điện để test tắt đột ngột + `Watchdog` kill tiến trình | Duy trì ghi hình cả 3 mắt xích `≥ 30 phút`; 100% phiếu đã ghi trên SSD không mất; tự khôi phục `≤ 60 s` |
| **`TC-06`** | **Heartbeat & Tamper Detection** | Rút dây mạng/tắt hộp AI; che ống kính và đẩy xoay góc camera `15°–30°`; ngắt luồng RTSP | Báo mất `Heartbeat ≤ 2 phút`; báo `Tamper ≤ 60 s`; báo mất RTSP `≤ 30 s` (kênh kỹ thuật riêng) |
| **`TC-07`** | **Ẩn danh Mờ mặt Kép** | Chọn ngẫu nhiên `500` khung hình từ các ảnh Push và clip bằng chứng (gồm người đứng nghiêng, đi ngang ở xa) | Tỷ lệ khuôn mặt được che mờ kín **`≥ 95%`**; `0%` dữ liệu sinh trắc học lưu lại |
| **`TC-08`** | **Bảo mật & Chống Can thiệp** | Quét `TLS 1.3/mTLS`; tháo ổ SSD gắn máy khác thử đọc; nạp gói OTA giả/hạ cấp; kiểm tra `RBAC` trái khu vực & `Audit Log` | Không đọc được dữ liệu khi tháo ổ (`AES-256`); chặn `100%` OTA giả & truy cập trái quyền; `Audit Log` ghi đủ `100%` |
| **`TC-09`** | **Đánh giá Offline & `0%` Data Leak** | Chạy `pHash/dHash` kiểm tra tách tập; chấm mô hình & `Ablation Study` trên tập `Locked Test` độc lập (kèm `Fairness` và chặn bản học lại xấu trên Bộ Vàng) | `0%` trùng lặp Train/Val/Test; đạt mục tiêu F1/Recall/Lọc đùa giỡn; `Fairness gap ≤ 10 điểm %`; bản xấu cố ý bị Bộ Vàng chặn `100%` |
| **`TC-10`** | **Điều kiện Khó Hiện trường** | Kiểm tra ngược sáng hành lang (`WDR`), che khuất `30–50%`, bậc cầu thang 3D (`Torso-Scale`), Pose hàng cuối lớp học đông và (nếu bật Kênh W) tập test độc lập mô hình giả & vật dễ nhầm tại Mục 3.1 | Cầu thang không báo sai do `Homography`; lớp học đông đạt Pose hàng cuối `≥ 80%`; Kênh W (nếu bật) đạt `mAP@0.5 ≥ 0.80` ở `≤ 10 m` |
| **`TC-11`** | **Chạy thử `Shadow Mode` 14 Ngày** | Vận hành thực tế **`14 ngày học` (`~3 tuần lịch`, Tuần 13–16)** tắt còi tại trường (sau khi vượt `TC-01`–`TC-10` và xong pháp lý mục 7.1), gắn nhãn hằng ngày & đối chiếu sổ sự việc | Báo Đỏ giả đạt `≤ 0.3–0.5 lần/ngày/cụm 8 cam` (hoặc `≤ 0.6` với Cấu hình A); ghi nhận & phân tích 100% ca bỏ sót; có văn bản duyệt bật còi |
| **`TC-12`** | **Xác nhận `trtexec` (Cấu hình A)** | Biên dịch & đo trực tiếp `trtexec + tegrastats` trên bo mạch `Jetson Orin Nano 8GB` (chế độ `25W`) | Chốt cứng thông lượng thật `3 cam @ 12 FPS` hoặc `4 cam @ 10 FPS`, tổng RAM `< 5.5 GB` (dư `> 30%`, khớp `TC-01`), không thermal throttling |
