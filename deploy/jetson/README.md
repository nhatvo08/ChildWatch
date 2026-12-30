# ChildWatch cho Jetson Orin Nano Super 8 GB · Một camera

**CHƯA KIỂM CHỨNG TRÊN JETSON.** Gói thử dùng TensorRT 10 trực tiếp cho cả bốn mô hình, gồm YuNet. Dùng nguồn thử được phép. Xem [hướng dẫn từng bước](../../docs/QUY_TRINH_JETSON_1CAM.md) trong kho mã.

## Bàn giao gói thử LAN

**ĐÃ ĐO THẬT trên máy phát triển.** Dựng gói mới bằng `deploy/jetson/package_for_jetson.py` và kiểm tra bằng `--verify` để tạo `runtime/jetson_bundle` (archive, `SHA256SUMS`, `bundle_manifest.json`, `release.draft.json`). Khi chuyển sang máy khác, mang archive, `SHA256SUMS` và `bundle_manifest.json` cùng nhau. Dùng `release.draft.json` để chuẩn bị hồ sơ phát hành.

| Giai đoạn | Việc cần làm |
|---|---|
| Chuẩn bị trước khi kết nối | Chuẩn bị Jetson Orin Nano Super 8 GB, NVMe, nguồn và tản nhiệt cho chế độ 25 W, JetPack tương ứng, camera H.264 một luồng, switch PoE, CA nội bộ, Android, iPhone và máy tính trực. Chuẩn bị phụ thuộc cài đặt trước nếu LAN bị cách ly. |
| Kết nối lần đầu | Ghi IP thật của Jetson, tên đăng nhập SSH và dấu vân tay SSH đã xác minh. Địa chỉ ví dụ trong tài liệu có thể trùng một máy khác. Xác nhận đồng bộ giờ, SSD, kiến trúc aarch64, phiên bản JetPack và chế độ nguồn. Chuyển gói vào thư mục mới, chạy `sha256sum -c SHA256SUMS` và làm theo [hướng dẫn chuyển gói](../../docs/QUY_TRINH_JETSON_1CAM.md#2-mang-mô-hình-từ-windows-sang-jetson). |
| Cài trên bàn thử | Dựng bốn engine trên Jetson. Cấu hình MediaMTX, HTTPS với IP Jetson trong SAN, CA tin cậy trên thiết bị nhận, ntfy mặc định từ chối truy cập và kênh thử riêng. Giữ chế độ im lặng khi kiểm tra hình đã che mặt, phân quyền, `/health` và `/v1/health`. Xác nhận bốn engine qua `verify_jetson_live.sh`. |
| Nghiệm thu | Thử ntfy trên từng thiết bị và khi khóa theo [quy trình đo thực địa](../../frontend/README.md#5-nghiệm-thu-ntfy-trên-jetson). Ghi rõ phạm vi đạt và thiết bị đủ điều kiện trực. Hoàn thành ba vòng camera, mất mạng và phục hồi, rồi đo tải 24 giờ ở 25 W theo [quy trình một camera](../../docs/QUY_TRINH_JETSON_1CAM.md). |
| Đưa vào sử dụng | Dùng bản phát hành đã ký và đã duyệt. Nếu thiết bị đã có dữ liệu, kiểm tra bản sao lưu nhất quán, thử khôi phục và chuẩn bị bản quay lui được phép. Chỉ chuyển bản trong cửa sổ bảo trì có người trực thay thế. |

## 1. Kiểm tra trước khi dùng hình ảnh tại trường

- Xác nhận hồ sơ sử dụng dữ liệu tại trường, quyền giám sát, thời hạn lưu và quyền dùng dữ liệu để học riêng. Chỉ chọn cho phép học khi có căn cứ và ghi mã văn bản. Bản gốc hoạt động ngay cả khi kho bổ sung trống.
- Cài JetPack phù hợp trên NVMe. Kiểm tra ổ chứa runtime được mã hóa bằng `lsblk`. Chuẩn bị giới hạn mạng, tài khoản dịch vụ, CA nội bộ, đồng bộ giờ và camera H.264 không âm thanh. Tránh ghi mật khẩu vào lịch sử lệnh hoặc Git.
- Gói thử không chứa mã huấn luyện mạng chính, dữ liệu huấn luyện hay bản ghi vận hành. Các trang quản trị được bảo vệ ở lớp API. Giới hạn cổng 443 và 8443 trong mạng trường. Dịch vụ 8000, 8090 và RTSP proxy chỉ nghe trên máy.

## 2. Chuẩn bị bản cài và cập nhật

Trên máy phát triển chạy `npm.cmd run build` trong frontend, sau đó chạy từ thư mục gốc.

```powershell
.venv/Scripts/python.exe -B training/scripts/export_jetson_onnx.py --verify-pack
.venv/Scripts/python.exe -B deploy/jetson/package_for_jetson.py
.venv/Scripts/python.exe -B deploy/jetson/package_for_jetson.py --verify
```

`runtime/jetson_bundle` chứa archive, SHA256SUMS, manifest và release.draft.json. Bản nháp chưa có chữ ký. Chỉ dùng archive chưa ký trên bàn thử được kiểm soát. Tách quy trình cấp phép, quét lỗ hổng và phê duyệt phát hành khỏi máy nhận. Trước khi phát hành cần kiểm kê cả thư viện hệ thống và quyền sử dụng trọng số. Thực hiện ký ngoài thiết bị với khóa phát hành đã được cấp. Tệp release.json đã ký phải có đúng danh sách đường dẫn trong gói, mã băm archive, version nguyên tăng dần, target `orin-nano-8gb-1cam`, licenses_approved đúng và max_unresolved_cvss dưới 7.

Trên thiết bị đã cài, dùng bản stage_release.py đang được tin cậy cùng /etc/childwatch/release-public.pem và /etc/childwatch/version do quản trị quản lý. Đặt release.json, release.sig và archive cùng thư mục. Chạy `python3 deploy/jetson/stage_release.py /path/to/release /path/to/new-empty-stage` với đích mới chưa tồn tại. Tùy chọn `--rollback` chỉ chấp nhận bản cũ đã ký kèm authorized_rollback_from khớp phiên bản hiện hành. Công cụ chỉ kiểm tra và giải nén. Quản trị cần kiểm thử, chuyển bản, cập nhật số phiên bản và giữ bản trước trong quy trình bảo trì. Luôn giữ dữ liệu và bí mật ngoài thư mục staging. Không chuyển bản nếu kiểm tra thất bại.

## 3. Cài trên bàn thử và thiết lập đường truyền

Sau khi xác thực gói, đặt thư mục childwatch-runtime tại /opt. Kiểm tra bộ cài trước khi chạy `sudo bash deploy/jetson/install_jetson.sh`. Bộ cài cần kho JetPack, TensorRT 10, CUDA 12, GStreamer và FFmpeg có libx264. Cài đặt sẽ dựng bốn engine cục bộ, kiểm tra tính toàn vẹn và chạy thử. Dùng `sudo -u safecam bash deploy/jetson/02_build_trt_engines.sh --check` để kiểm lại. Khi dịch vụ đang dừng, thử ba vòng trên clip có hai người với `sudo -u safecam .venv/bin/python -m deploy.jetson.check_fp16_clip /duong-dan/canh-thu.mp4`.

1. Dùng env.example làm mẫu cho /etc/childwatch/childwatch.env. Đặt MTX_PATHS_CAM1_SOURCE cho một camera duy nhất. Khai báo CHILDWATCH_ADMIN_PASSWORD tối thiểu 12 ký tự và CHILDWATCH_ADMIN_TOTP bí mật Base32 ngẫu nhiên 32 ký tự đã đăng ký trong ứng dụng xác thực. Chỉ dùng để khởi tạo lần đầu. Sau khi có tài khoản, xóa giá trị khởi tạo khỏi tệp và khởi động lại. Dịch vụ trường yêu cầu xác thực và mặc định im lặng khi chưa duyệt.
2. Cài server.crt và server.key ở /etc/childwatch. Chứng thư cần bao gồm IP LAN của máy. Chỉ cho phép dịch vụ cần thiết đọc khóa. Cài CA vào máy gửi và thiết bị nhận. Kiểm tra cấu hình mẫu nginx-childwatch.conf, cài vào /etc/nginx/conf.d, chạy `sudo nginx -t` trước khi bật. Bảo đảm tường lửa giới hạn mạng nội bộ.
3. Máy chủ ntfy mặc định từ chối truy cập. Đặt base-url HTTPS cổng 8443, tạo quyền gửi bằng token, quyền đọc riêng cho mỗi người trực, trực tổng, kỹ thuật và BGH. Cấu hình CHILDWATCH_NTFY_USER_<username> cho từng giám thị. Dùng tên tài khoản viết thường. Chỉ dùng HTTPS với IP LAN, không chuyển hướng, không gửi ảnh. Ấn thông báo mở đúng phiếu sau đăng nhập. Khi đổi cấu hình kiểm tra lại các tệp dịch vụ có sẵn vì trình cài không ghi đè tệp môi trường.
4. Khởi động nginx, ntfy, mediamtx và safecam. Truy cập HTTPS, kiểm tra đăng nhập, thiết lập lịch trực, kiểm tra quyền người dùng, hình đã che mặt, mất kết nối và đồng hồ. Trên một máy giám sát độc lập, từ thư mục gốc của gói đã giải nén chạy `python3 deploy/jetson/watch_camera.py "https://${jetson_ip}"`, với `jetson_ip` là IPv4 LAN đã xác minh trên máy giám sát. Chuyển đầu ra ALERT và RECOVERED tới kênh trực kỹ thuật của trường. Không thể phát hiện mất điện toàn thiết bị chỉ bằng tiến trình trên chính máy đó.

## 4. Cổng nghiệm thu tại thiết bị

Chế độ FP16 cho phép một số lớp chạy FP32. VideoMAE yêu cầu FP16 ở các phép nhân ma trận với trọng số hai chiều. Nếu TensorRT không đáp ứng, bước dựng sẽ dừng. Không hạ tiêu chí để vượt qua. Với engine đã nạp, hệ thống chỉ đếm lớp tính toán nhận và xuất FP16, không tính chuyển kiểu. Số lớp có thể khác giữa GPU, phiên bản TensorRT và lần dựng. Lúc chưa có cặp người, việc thiếu lượt chạy nhánh cặp người là bình thường. Chưa đủ bằng chứng thì chưa đạt nghiệm thu.

Cho hai người lớn tham gia thử đi gần nhau để cả hai nhánh phân tích cặp người nhận đủ dữ liệu. Chạy `sudo bash deploy/jetson/verify_jetson_live.sh`. Phải thấy bốn tên trong `verified_trt_fp16` với số lớp FP16, số lượt chạy thực dương và không có lỗi. Chế độ hỗn hợp vẫn có thể dùng FP32 ở một số lớp. Công cụ không tự gửi thông báo. Xác nhận đăng ký kênh và độ trễ với người nhận thử được cho phép. Đo ba vòng trên thiết bị thực, theo dõi `tegrastats` 24 giờ ở 25 W. Kiểm tra 12 hình/giây, RAM dưới 5,5 GB, nhiệt độ dưới 80 °C, khởi động lại dưới 10 giây, phát cảnh báo trong 3 giây, thông báo kỹ thuật sau 60 giây, nối lại sau mất mạng và phát bù đúng một lần. Đo độ trễ bên nhận độc lập với thời gian máy chủ trả lời.

Trong Huấn luyện, chỉ xác nhận ngày học đã được đối chiếu. Hệ thống yêu cầu ít nhất một giờ có hình mỗi ngày tính theo mẫu 30 giây, đủ 14 ngày học, không còn hồ sơ cần đối chiếu, không có bỏ sót đã xác nhận và tối đa 8 báo đỏ giả. Mốc một giờ là giả định kiểm thử. Thời gian không quan sát được cần xác minh riêng. Cửa sổ bảy ngày của bản gợi ý độc lập với mốc 14 ngày. Không lấy các lượt kiểm thử trên PC thay cho hai giai đoạn này.

## 5. Kiểm tra nâng cấp vùng cấm, xem riêng và clip 8 + 7

- Sao lưu cơ sở dữ liệu và bản chạy trước trong kho nội bộ đã mã hóa. Bản mới bổ sung quyền clear_live mặc định tắt, bảng ảnh mẫu và dữ liệu vùng. Khi quay lui về chương trình cũ cần khôi phục cả bản dữ liệu tương ứng vì chương trình cũ sẽ từ chối đọc loại phiếu mới.
- Qua HTTPS nội bộ, đăng nhập admin và mở Tài khoản để cấp quyền xem riêng cho admin có quyền camera. Đăng nhập lại sau khi sửa. Tại Giám sát, xác thực lại bằng mật khẩu và mã mới chưa dùng. Nginx phải chuyển tiếp đúng Host, địa chỉ khách, giao thức HTTPS và nâng cấp WebSocket. Chỉ tin tiêu đề chuyển tiếp từ proxy cục bộ. Không bật ghi nội dung WebSocket hoặc lưu ảnh rõ. Dùng một máy giám thị và một thẻ khác kiểm tra chỉ phiên được cấp hình rõ mới thay đổi. Thử ẩn thẻ, thu hồi quyền và hết hạn 5 phút.
- Tại Huấn luyện → Thiết lập camera → Khu vực, lấy ảnh đã che, đặt tên và vẽ vùng cấm. Dừng camera, lưu rồi mở lại. Thử một người vào, người thứ hai vào, rời vùng đủ 2 giây rồi quay lại. Đo thời gian từ khung nguồn đến bàn trực, mục tiêu p95 dưới 1 giây. Theo dõi độ trễ kênh dự phòng và việc không gửi bù phiếu đã nhận. Xác nhận đúng góc trước khi vận hành, chọn Đổi góc camera và vẽ lại khi di chuyển camera.
- Kiểm tra đồng thời cảnh báo vùng, clip xô xát và xem riêng. Gửi phiếu ngay. Clip có đủ hình phải có mốc bắt đầu ở giây thứ 8, kết thúc ở giây thứ 15, không có âm thanh và đã che mặt. Đo bộ nhớ khi giữ lịch sử tối đa 210 khung và khi nén hai clip. Kiểm tra cảnh thiếu dữ liệu bằng ngắt và nối lại nguồn. Tránh dùng clip thiếu cho học. Lưu ý bộ đệm giữ tối đa 17 giây theo thời gian nguồn.
- Trong Dạy camera, kiểm tra quyền học, ngưỡng số mẫu và ngày đối chiếu trước khi tạo bản thử. Thử thu hồi quyền, từ chối phiên bản kém và quay lui. Bản hỗ trợ chỉ đưa gợi ý trên phiếu vàng. Giữ im lặng cho đến khi đạt tiêu chí thực địa.
