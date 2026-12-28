# ChildWatch một camera · Biên bản kiểm thử 28/12/2026

**Kết luận** — Có thể chuyển gói sang bàn thử Jetson. Chưa nghiệm thu để phát cảnh báo cho trường. Mã triển khai nằm tại commit `1a5caa9`. Xem [đặc tả 48 đầu việc và 20 yêu cầu học bổ sung](DAC_TA_BO_SUNG_1CAM.md), [hợp đồng API](API_CONTRACT.md) và [quy trình thiết bị](../deploy/jetson/README.md).

## ĐÃ ĐO THẬT trên máy phát triển Windows

Cố định một nguồn, dữ liệu ban đầu, trọng số ONNX và cấu hình ngưỡng. Thử trên bản sao tạm với CHILDWATCH_ROOT riêng, tắt tự khởi động camera và kênh gửi thật. Không dùng lại locked_test hoặc cross_test để điều chỉnh ngưỡng. Các lượt lặp kiểm tra độ ổn định phần mềm. Chúng không bổ sung mẫu độc lập để ước tính độ chính xác.

| Nhóm | Lượt 1 | Lượt 2 | Lượt 3 | Đầu ra xác nhận |
|---|---|---|---|---|
| Vận hành, quyền, lịch trực, sự kiện | 12/12 | 12/12 | 12/12 | Phiên đăng nhập, thu hồi, ca trùng, tự báo bỏ sót, phân quyền, hàng đợi, tách demo |
| Xử lý hình và quản lý mô hình | 14/14 | 14/14 | 14/14 | Công thức hợp nhất, ngã theo thời gian, clip đủ và thiếu, che mặt, chuyển cấu hình |
| Học bổ sung và nghiệp vụ | 4/4 | 4/4 | 4/4 | Thu hồi quyền, đổi góc, chặn học khi thiếu mẫu, tách nhóm ngày |
| Kiểm tra phát hành và giao diện tĩnh | 5/5 | 5/5 | 5/5 | Từ cấm, tải trang, loại dữ liệu phát triển, từ chối cấu hình thiếu, từ chối hạ cấp không duyệt |
| Tích hợp lần đầu, pytest -v backend/tests | 34/34 | 34/34 | 34/34 | Gồm hai clip thật, MJPEG, WebSocket, 5 trang và kiểm thử hồi quy |
| Tích hợp sau sửa, pytest -v backend/tests | 34/34 · 60,86 giây | 34/34 · 62,69 giây | 34/34 · 56,62 giây | Mã thoát 0. Log cục bộ trong runtime/checks_1cam/final-1.log đến final-3.log |
| Kiểu dữ liệu và dựng giao diện | Đạt | Đạt | Đạt | npm run typecheck và npm run build sau sửa nhãn và bàn phím |
| Xác minh ONNX | Đạt | Đạt | Đạt | export_jetson_onnx.py --verify-pack kiểm 4 tệp, fusion_config.json và SHA256SUMS |
| Cú pháp Bash, đóng gói và kiểm tra gói | Đạt | Đạt | Đạt | bash -n cho 3 script, package_for_jetson.py và --verify |

Các nhóm có bài kiểm thử giao nhau. Không cộng số lượng giữa các dòng. Một số lần Python kết thúc hiện cảnh báo `pyreadline3 Console.__del__` trên Windows, mã thoát 0. Lần đầu phát triển có lỗi thụt dòng khi thu thập bài kiểm thử, đã sửa trước các lượt đạt. Kiểm tra trình duyệt ban đầu thao tác trước khi hộp chi tiết mở, đã sửa thứ tự chờ của phép thử.

### Phát hết từng clip

Phát từ đầu đến hết cùng ba tệp demo qua API camera, lấy phiếu mới trong SQLite sau mỗi lần. Bật cờ yêu cầu tắt che mặt để kiểm tra máy chủ vẫn buộc bảo vệ hình. Các phiếu thử không làm tăng số liệu BGH và không gửi ra kênh thật.

| Tệp | Lượt 1 | Lượt 2 | Lượt 3 | Nhận xét |
|---|---|---|---|---|
| demo_fight_01.mp4 | 1 vàng | 1 vàng | 1 vàng | Phát hiện cần người xem. Không có cảnh báo đỏ khẩn. |
| demo_fall_01.mp4 | 1 đỏ | 1 đỏ | 1 đỏ | Đúng loại té ngã trên clip này. |
| demo_playful_01.mp4 | 1 vàng | Không phiếu | 1 vàng | Còn báo nhầm và kết quả chưa ổn định. |

Trước sửa, nhánh hình trả điểm khi cặp người đã tách, làm mất kết quả. Mã mới ghép đúng dữ liệu xương tại lần gửi và sử dụng mỗi kết quả hình một lần. Tốc độ phát tệp trên CPU cũng làm sai thời gian ngã và sinh nhiều phiếu. Mã mới lấy mốc của nguồn ghi hình cho tốc độ ngã, thời lượng chứng cứ và thời gian chống lặp. Cần kiểm tra thêm biến động lịch chạy bất đồng bộ, cảnh đông người và các hoạt động dễ gây nhầm. Không giảm độ nhạy chỉ để qua ba tệp này.

### Trình duyệt

Chrome với kho thử và khóa thử tạm thời. Đăng nhập, mở năm trang, tạo báo cáo bỏ sót, nhận việc rồi đăng xuất tại 375, 768 và 1440 px. Sau sửa, 15 lượt kiểm tra trang không có tràn ngang toàn trang, lỗi JavaScript, phản hồi HTTP lỗi hoặc vi phạm trong phạm vi quét axe-core WCAG 2 A/AA và 2.1 AA. Chưa có ảnh chuẩn để so sánh tự động. Chưa đánh giá đầy đủ trình đọc màn hình, thiết bị di động thực, thông báo nền hay hiệu năng mạng trường.

### Gói chuyển giao

`runtime/jetson_bundle/childwatch_jetson_runtime.tar.gz` có 92 tệp, 125.383.598 byte. Kiểm tra lại từng tệp trong archive khớp nội dung làm việc, chuẩn hóa xuống dòng Linux cho tệp dịch vụ và lệnh. SHA-256 bản cuối là `376e7f3b1e89300ad107222cfa9d211691bab48829850bb34b8d3e0676b79555`. Đóng gói lại có thể đổi mã băm theo giờ tạo. Gói nằm cục bộ, chưa ký và chưa phát hành lên thiết bị. Git không chứa archive, video, cơ sở dữ liệu, khóa hay trọng số ONNX.

## Phạm vi chức năng và giới hạn

| Mã | Hiện có | Cần kiểm chứng hoặc hoàn thiện |
|---|---|---|
| CN01, CN02, CN03 | Tài khoản, TOTP quản trị, phân quyền, nhật ký chuỗi băm, cấm phát media cũ thiếu chứng cứ đã che mặt, kênh LAN HTTPS và cấu hình nội bộ | Kiểm tra CA, ACL ntfy, ổ mã hóa, hồ sơ cho phép giám sát riêng với quyền học và giấy phép từng thành phần tại trường. Nhật ký cần điểm đối chiếu bên ngoài nếu chống sửa bởi người quản trị máy. |
| CN04–CN07, CN23 | Một nguồn, vùng loại, hiệu chuẩn bốn điểm, theo dõi mất luồng, ảnh đứng và lệch góc, chrony, watchdog, chạy im lặng | Kiểm tra RTSP thật, thay ánh sáng, rút dây, mất điện và giám sát độc lập. Phát hiện dịch góc chỉ dựa vào hình tham chiếu trong phiên, cần người xác nhận đổi góc. |
| CN09–CN12 | Duyệt xoay vòng nhiều cặp, hợp nhất theo logit, phân biệt dấu hiệu dồn góc, đi cùng hướng và ngã | Dồn góc và ngã còn dựa vào quy tắc. Thiếu kiểm định cảnh trường thực. Đùa giỡn còn tạo báo nhầm. Không suy diễn ý định từ nhãn máy. |
| CN14–CN16, CN18–CN20 | Lịch trực, 60 giây, nhắc 24 giờ, tổng hợp tồn 7 ngày, duyệt độc lập, đánh dấu bỏ sót, bằng chứng, gửi bù và báo cáo BGH | Cần đo giao tin và xác nhận trên điện thoại thật, độ trễ thực và xóa dữ liệu qua chu kỳ 30 ngày. Hàng đợi có thể thử lại khi mất xác nhận từ máy nhận. Báo cáo không ước lượng thời gian mất điện khi không có dữ liệu. |
| CN21, CN22, TH01–TH20 | Phân biệt máy huấn luyện và máy chạy, nhận phản hồi, học thống kê theo giờ và 6 ô, bản thử hồi quy logistic riêng cho ca vàng, đối chiếu ngày khác, thu hồi và quay lui | Chưa tự huấn luyện lại hai mạng gốc. Không tự giảm báo đỏ. Mẫu ngã giữ nhãn riêng. Báo bỏ sót thủ công không có clip. Chưa có mẫu thực để duyệt, chưa có bản bổ sung được đưa vào hoạt động. Chưa kiểm định bằng tập neo độc lập từ trường, chưa đo đầy đủ hướng di chuyển hay tải theo ngày. |
| CN08, CN23 | Kiểm tra gói và mã băm, điều kiện phiên bản và phê duyệt, công cụ kiểm chữ ký trước khi giải nén, mẫu cấu hình dịch vụ | Cần ký bằng khóa tin cậy, quét phụ thuộc, kiểm kê quyền, thực nghiệm quay lui và đo trên bo mạch. Chưa có chuyển phiên bản hệ thống tự động. |

Hai mục ngoài cấu hình một camera vẫn giữ nguyên giới hạn. Không thêm kênh vũ khí, âm thanh hay thiết bị chuyên dụng.

## Cách hiểu phần tự học

- Mặc định kho bổ sung trống và quyền học tắt. Có thể dùng camera với bộ gốc. Khi được phép, lưu thống kê bối cảnh mỗi 5 phút trong lúc bình thường và chờ duyệt. Xác nhận báo nhầm, đùa giỡn, sự cố thật hoặc chưa chắc trong Sự kiện. Nhận việc vẫn để phiếu mở.
- Tập học gợi ý dùng các ca vàng có clip đủ ngữ cảnh, đã che mặt và có kết luận. Loại clip hỏng hoặc trùng theo dấu vết ba khung hình. Chia theo ngày và so sánh trên các ngày chưa học. Đường cơ sở xếp mọi phiếu vàng vào diện cần xem. Tỷ lệ trong bảng này chỉ đo xếp ưu tiên trong các phiếu vàng.
- Khi cấu hình mức tối thiểu khác 0 và có thay đổi nhãn, hệ thống thử chuẩn bị bản học mới. Cần đủ hai lớp ở cả hai nhóm, ít nhất ba ngày, có cải thiện, không tăng số bỏ sót, không tăng tỷ lệ báo nhầm và không giảm tỷ lệ phát hiện quá một điểm phần trăm. Cần thêm 7 ngày có dữ liệu và phê duyệt. Có thể quay về mặc định hoặc hai phiên bản hợp lệ trước đó. Sửa nhãn, đổi góc, xóa mẫu hoặc thu hồi quyền có thể làm mất hiệu lực phiên bản phụ thuộc.
- Chế độ trường bắt đầu im lặng, cần đối chiếu 14 ngày học và phê duyệt bằng văn bản. Mốc tối thiểu 1 giờ có hình mỗi ngày là giả định triển khai. Số liệu được lấy mẫu 30 giây, cần đối chiếu lịch học thực. Các bài thử mô phỏng điều kiện duyệt không thay thế thời gian theo dõi thực.

## CHƯA KIỂM CHỨNG TRÊN JETSON

Báo cáo đo cũ `runtime/benchmark_results.json` có cross_test gồm 5 ca dương, phát hiện 1, bỏ sót 4, recall 20%, F1 33,33%. Không có ca âm để đánh giá báo nhầm. `runtime/onnx_parity_report.json` ghi 100 mẫu cho mỗi nhánh phân loại và 74 mẫu tư thế. Kiểm SHA không thay thế kiểm định số học trên đủ 100 mẫu tư thế. Không chấm lại các tập khóa.

Cần thêm tập độc lập đủ cả hai lớp và các nhóm đùa giỡn, cúi, ngồi, ngã, dồn góc. Trên Jetson cần đo thực thi từng mô hình, NVDEC, FPS, RAM, nhiệt, độ trễ, 25 W và vận hành liên tục. YuNet hiện chạy qua OpenCV. Cổng kiểm tra chưa có bằng chứng 4/4 TensorRT FP16 nên sẽ chặn xác nhận đạt. Không được diễn giải ba lượt trên Windows là nghiệm thu phần cứng.
