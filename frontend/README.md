# Frontend — ChildWatch Web App (Next.js Static Export)

Giao diện quản trị và giám sát 1 Camera cho **ChildWatch (Full Config A)**.
Ứng dụng dùng **Next.js App Router + TypeScript + Tailwind CSS** với cấu hình `output: 'export'` trong `next.config.ts` để build gói tĩnh vào `frontend/out/`, sau đó được **FastAPI phục vụ trực tiếp tại cổng `8000`** (không cài Node.js trên Jetson Orin Nano).

## 1. Quy Chuẩn Giao Diện Sạch (Human-First, Zero AI-Slop)

### Bảng màu & Bố cục
- **Light Mode — Warm Editorial Cream:** nền `#F5F1E9`, bề mặt thẻ `#FDFCF9`, đường viền trung tính ấm, độ tương phản chữ đạt WCAG AA.
- **Dark Mode — Architectural Graphite:** nền `#121211`, bề mặt thẻ `#1A1A18`, chữ sáng dễ đọc lâu dài cho phòng trực giám thị.
- **Navigation Rail:** gọn `76–80px` bên trái trên màn hình rộng (thanh dưới trên di động), hiển thị theo quyền tài khoản với 5 lối điều hướng thật (`/`, `/events/`, `/reports/`, `/accounts/`, `/training/`).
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

## 3. Lệnh Phát Triển & Build Tĩnh

```powershell
cd frontend
npm install
npm run build
# Kiểm tra gói tĩnh sinh tại frontend/out/index.html và phục vụ qua FastAPI:
cd ..
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

## 4. Cảnh báo trong mạng LAN

1. Quản trị viên cấu hình Jetson, chứng thư và CA tin cậy, tài khoản cá nhân có quyền camera và lịch trực chính/dự phòng. Từ thiết bị trong LAN, kiểm tra `https://<IP-Jetson>/health` và `https://<IP-Jetson>:8443/v1/health`. Các bước cấp CA, kiểm tra dịch vụ và tạo quyền đọc riêng có trong [quy trình Jetson một camera](../docs/QUY_TRINH_JETSON_1CAM.md#6-mở-hệ-thống-lần-đầu).
2. Trên từng thiết bị, mở `https://<IP-Jetson>/`, đăng nhập, vào **Giám sát** và bấm **Bật chuông**. Cấp quyền thông báo nếu trình duyệt hỏi. Khi trình duyệt báo không hỗ trợ hoặc không tạo được thông báo, dùng phiếu khẩn trên trang đang mở. Với đường nhận tin ntfy, thêm máy chủ `https://<IP-Jetson>:8443` và đăng ký đúng chủ đề bằng tài khoản chỉ đọc đã cấp.
3. Thử một tin văn bản trên kênh thử và kiểm tra chỉ người được cấp quyền đọc tin. Tiếp theo tạo phiếu thử qua ChildWatch trên hệ thống thử đã được phép phát cảnh báo. Từ tin nhắn hoặc **Mở phiếu khẩn**, mở đúng mã phiếu, đăng nhập lại nếu cần, rồi bấm **Đã nhận**. Ảnh và clip được xem trong phiếu theo quyền camera. Tin theo ca chứa văn bản và liên kết phiếu khi địa chỉ web nội bộ hợp lệ.
4. Tạo phiếu khác và để quá 60 giây. Kiểm tra nhắc người trực chính và chuyển người dự phòng khi hai kênh khác nhau. Nếu hai người cùng trỏ một kênh thì chỉ nhắc một lần ở mốc này. Khi thiếu kênh cá nhân, kiểm tra chuyển về bàn trực. Ghi riêng mốc máy chủ nhận tin, mốc tin xuất hiện trên thiết bị, và mốc người trực bấm **Đã nhận**.

| Thiết bị | Cách dùng và kiểm tra tại bàn trực |
|---|---|
| Máy tính | Mở ChildWatch và thử chuông, thông báo trình duyệt và liên kết mở phiếu. Kiểm tra thêm khi chuyển sang **Sự kiện**, đóng thẻ hoặc cho máy ngủ. |
| Android | Mở ChildWatch để xử lý phiếu. Thử ứng dụng ntfy với quyền thông báo, khi khóa máy, khi bật tiết kiệm pin và sau khi ngắt rồi nối lại Wi‑Fi. |
| iPhone | Mở ChildWatch bằng Safari để xem và nhận phiếu. Thử riêng ntfy khi mở ứng dụng và khi khóa màn hình. Cấu hình ntfy của dự án để trống relay bên ngoài, vì vậy khả năng báo ngay khi khóa máy cần được kiểm chứng tại chỗ. |

Trước khi bàn giao, chạy các ca thử với thiết bị thật, kể cả khi ngắt Internet và giữ LAN. Ghi hệ điều hành, mã phiếu, tin trùng hoặc thiếu, kết quả mở liên kết và từng mốc thời gian theo [mục 5 bên dưới](#5-nghiệm-thu-ntfy-trên-jetson) và [quy trình Jetson một camera](../docs/QUY_TRINH_JETSON_1CAM.md).

### Kết quả ngày 29/12/2026

- **ĐÃ ĐO THẬT · HTTPS nội bộ (29/12/2026).** Phép thử cục bộ với SQLite riêng và đầu nhận HTTPS tạm trên IP Wi‑Fi của cùng máy Windows trả mã thoát 0 (script thử tạm trong `runtime/qa/` đã được dọn sau kiểm thử). Máy chủ thử từ chối yêu cầu thiếu token (403). Luồng thật của ChildWatch nhận 503 ở lần gửi đầu, gửi bù thành công sau 5 giây và nhắc/chuyển dự phòng ở mốc 60 giây theo đồng hồ thử. Đã kiểm tra yêu cầu chỉ có văn bản, liên kết đúng mã, chuyển về bàn trực khi thiếu kênh cá nhân và ngừng leo thang sau **Đã nhận**.
- **ĐÃ ĐO THẬT · Kiểm thử tự động.** `python -m pytest -q backend/tests/test_lan_alerts.py backend/tests/test_operations.py` đạt 9/9 và `python -m pytest -v backend/tests` đạt 64/64. `npm.cmd --prefix frontend run build`, `npm.cmd --prefix frontend run typecheck` và `node frontend/tests/lan-smoke.cjs` đều trả mã thoát 0. Bộ mô phỏng đạt 8/8 nhóm kiểm tra và tải được 5 trang ở 375, 768 và 1440 px, không phát hiện tràn ngang hay từ kỹ thuật bị cấm ở hai trang vận hành.
- **CHƯA KIỂM CHỨNG TRÊN JETSON.** Phép thử HTTPS dùng đầu nhận tạm. Cần kiểm tra ntfy thật, quyền đọc giữa các chủ đề, nhận trên thiết bị vật lý, nhận nền hoặc khi khóa màn hình và độ trễ p95.

| Hồ sơ Playwright trên Chrome 159 (Windows) | Kết quả với API, WebSocket và thông báo mô phỏng |
|---|---|
| Desktop Chrome, 1280 px | Thông báo mô phỏng được tạo. Bấm thông báo mở đúng phiếu và gửi **Đã nhận**. |
| Android Pixel 7, 412 px | Khi bộ thử buộc trình duyệt từ chối tạo thông báo, phiếu vẫn hiện. Bấm **Mở phiếu khẩn** rồi **Đã nhận** thành công. |
| iPhone 15, 393 px | Khi bộ thử ẩn API thông báo, phiếu vẫn hiện. Mở liên kết lúc hết phiên, đăng nhập rồi quay về đúng phiếu và bấm **Đã nhận**. |

Cả ba hồ sơ khởi tạo được âm thanh trong trình duyệt thử và tải khung hình mới sau khi mô phỏng mất tín hiệu. Các hồ sơ điện thoại chạy trên Chromium với cấu hình thiết bị của Playwright. Safari, âm thanh trên loa thật và thông báo của hệ điều hành cần được thử tại chỗ.

Chạy lại từ thư mục gốc trên máy phát triển. Bộ mô phỏng dùng Chrome đã cài. Đặt `CHROME_PATH` nếu Chrome nằm ngoài đường dẫn mặc định của Windows.

```powershell
npm.cmd --prefix frontend run build
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix runtime/qa install --no-save playwright-core@1.66.1 axe-core@4.14.1
node frontend/tests/lan-smoke.cjs
.\.venv\Scripts\python.exe -m pytest -q backend/tests/test_lan_alerts.py backend/tests/test_operations.py
```

### Đối chiếu luồng theo vai trò

Luồng phân ca, nhận phiếu, duyệt sự cố và phân quyền được trình bày theo vai trò trong [bảng chức năng theo vai trò](../outputs/01a2bb17-b7d2-78e1-bf1b-2219f6103d3a/ChildWatch_Chuc_nang_theo_vai_tro.xlsx).

## 5. Nghiệm thu ntfy trên Jetson

**CHƯA KIỂM CHỨNG TRÊN JETSON (29/12/2026).** Chưa có Jetson thử nghiệm. Cả Android, iPhone và máy tính đều chưa có lượt đo thực địa ở trạng thái đang mở hoặc khóa màn hình, chưa có số đo p95 cho tiêu chí TC-02.

1. Sau khi hoàn tất [chuẩn bị Jetson](../deploy/jetson/README.md#bàn-giao-gói-thử-lan), xác nhận địa chỉ IP thật, CA và hai điểm kiểm tra HTTPS. Tạo kênh thử riêng với quyền gửi và quyền đọc giới hạn. Ghi phiên bản hệ điều hành, ứng dụng hoặc trình duyệt, quyền thông báo, chế độ tập trung, tiết kiệm pin và trạng thái có Internet.
2. Trong chế độ im lặng, gửi một tin văn bản trung tính trực tiếp từ Jetson tới kênh thử theo [bước kiểm tra đường truyền và quyền kênh](../docs/QUY_TRINH_JETSON_1CAM.md#6-mở-hệ-thống-lần-đầu). Kiểm tra từng thiết bị khi đang mở, sau khi khóa đủ 15 phút và sau khi ngắt Internet nhưng giữ LAN. Máy tính khóa khi vẫn thức là một điều kiện riêng. Nếu cần dùng khi máy ngủ, thử thêm trạng thái ngủ. Kiểm tra người ngoài kênh bị từ chối và liên kết thử mở được ChildWatch qua HTTPS.
3. Để đo **TC-02**, dùng camera hoặc nguồn RTSP thử đã được phép phát cảnh báo tới kênh thử. Chọn tình huống lặp được, chẳng hạn lượt vào vùng cấm với người lớn, có mốc kích hoạt xác định trước. Chạy 100 sự kiện riêng cho mỗi điều kiện cần nghiệm thu. Phiếu nhập tay và video mẫu tải từ giao diện không vào hàng đợi ntfy theo ca. Phép gửi thẳng ntfy ở bước 2 xác minh đường nhận tin và quyền kênh.
4. Với từng mã phiếu, ghi `T0` là mốc kích hoạt trên nguồn, `T_ntfy` là mốc máy chủ chấp nhận, `T_hiện` là lúc thông báo thực sự hiện trên thiết bị. Dùng đồng hồ đồng bộ hoặc máy quay ngoài ghi mốc kích hoạt và màn hình thiết bị thử trên cùng trục thời gian. Ghi độ lệch đồng hồ và cách lấy mốc vào bằng chứng. Loại thời điểm mở khóa, thao tác **Đã nhận** và HTTP 2xx khỏi phép ghi `T_hiện`. Nếu hết cửa sổ quan sát đã chốt đầu đợt mà chưa thấy tin, ghi **Không hiện**, thời gian chờ và tin đến muộn nếu có.
5. Ghi đầy đủ từng dòng đo theo thiết bị và trạng thái màn hình vào biên bản thực địa. Có thể cho ba thiết bị cùng nhận một loạt tin trên kênh thử và ghi một dòng riêng cho từng thiết bị. Để trống `T_ntfy` nếu nhật ký máy chủ không cung cấp được mốc chấp nhận theo mã. p95 là độ trễ thứ 95 sau khi xếp tăng dần đủ 100 giá trị `(T_hiện − T0) / 1000` tính bằng giây. Báo riêng tin không hiện và tin trùng. Giữ trống p95 nếu thiếu số đo. Lưu bằng chứng theo mã phiếu thử và đợt đo.

Trong cấu hình LAN hiện có, Android có thể dùng **Instant delivery** của ntfy. ntfy ghi rõ iOS cần chuyển yêu cầu thăm dò qua máy chủ có kết nối dịch vụ đẩy để nhận nền tức thời. Cấu hình ChildWatch để trống relay bên ngoài. Ghi kết quả iPhone khi khóa riêng để quyết định thiết bị nào đủ điều kiện trực khẩn. [Hướng dẫn ntfy cho điện thoại](https://docs.ntfy.sh/subscribe/phone/#instant-delivery), [cấu hình thông báo iOS](https://docs.ntfy.sh/config/#ios-instant-notifications).
