# ChildWatch · Kết quả triển khai một camera

**ĐÃ ĐO THẬT trên Windows** · Phạm vi [kế hoạch EPIC-08](KE_HOACH_1CAM_VUNG_CAM.md). Giữ dữ liệu ban đầu, bốn mô hình và ngưỡng hiện hành. Chưa huấn luyện lại các mạng chính. Mọi phép thử với tài khoản, phiếu và ví dụ dùng kho thử, không gửi thông báo tới người trực thật.

## Đầu ra

| Mở ở đâu | Kết quả |
|---|---|
| Sự kiện → phiếu xô xát hoặc dồn góc | Ba ảnh đã che mặt, trạng thái nén, MP4 không tiếng, vạch mốc máy phát hiện và nút phát từ đầu hoặc từ mốc. Phiếu được tạo trước khi có clip. Nếu máy báo trễ 2 giây, vẫn lấy từ T−8 đến T+7 theo thời gian nguồn. T chưa được người duyệt xác nhận là mốc ước lượng. |
| Huấn luyện → Thiết lập camera → Khu vực | Ảnh đã che khi nguồn chạy, vẽ bằng chạm hoặc nhập tọa độ, xem thử, dừng nguồn để lưu. Có tên, trạng thái, người sửa và phục hồi bản trước. Vùng cấm dùng tỉ lệ ảnh. Vùng loại trừ giữ tọa độ cũ. Đổi góc chủ động sẽ xóa cấu hình cũ. |
| Giám sát, Sự kiện và Báo cáo | Một người trong vùng đã đủ tạo phiếu khẩn. Đếm theo lượt có người, chờ trống liên tục 2 giây trước lượt mới. Gián đoạn kết nối hủy thời gian chờ trống. Xác nhận vào vùng có nhãn riêng. Báo cáo nhóm theo tên vùng, số lượt liên kết với phiếu bạo lực và thời gian nhận trung bình. Thời gian mất hình tính chung cho một camera. |
| Tài khoản → Giám sát | Quyền xem rõ mặc định tắt. Chỉ admin có quyền camera và xem rõ, qua HTTPS trong mạng nội bộ, xác thực lại bằng mật khẩu và mã dùng một lần mới. Tối đa 5 phút. Đổi trang, ẩn thẻ, mất quyền hoặc mất nguồn sẽ kết thúc. Tách hình rõ khỏi đường ảnh chung và bằng chứng. Không có nút lưu hay tải bản gốc. |
| Huấn luyện → Dạy camera | Bốn bước duyệt ví dụ, kiểm tra dữ liệu, thử bản mới, quyết định. Ảnh cảnh bình thường chỉ có khi đã cấp quyền thu mẫu, được xóa khỏi kho ảnh khi duyệt, thu hồi hoặc quá hạn. Mẫu cũ thiếu ảnh hiện thống kê. Tách ngày học và đối chiếu, chỉ cho áp dụng bản gợi ý ca vàng sau 7 ngày đạt điều kiện và có người duyệt. Có thể quay lui. Thông số kỹ thuật nằm trong Nâng cao. |

## Kiểm thử theo bước

Mỗi dòng dưới đây chạy lại ba lượt sau sửa, mã thoát 0. Các nhóm có bài trùng nhau. Lệnh Python dùng môi trường .venv. Phần tích hợp đặt CHILDWATCH_ROOT ở bản sao chứa mô hình ONNX và ba clip mẫu, không tự mở camera. Nhật ký cục bộ nằm trong runtime/qa.

| Bước | Lệnh và bằng chứng | Lượt 1 | Lượt 2 | Lượt 3 |
|---|---|---:|---:|---:|
| B1 · Hợp đồng và tương thích | python -m pytest -q backend/tests/test_core_foundation.py backend/tests/test_stream_events.py | 7/7 | 7/7 | 7/7 |
| B2 · Video và thời gian | python -m pytest -q backend/tests/test_evidence.py backend/tests/test_temporal.py backend/tests/test_stream_events.py backend/tests/test_adaptation.py | 16/16 | 16/16 | 16/16 |
| B3 · Khu vực và vận hành | python -m pytest -q backend/tests/test_zones.py backend/tests/test_operations.py | 5/5 | 5/5 | 5/5 |
| B4 · Xem riêng và thu hồi | python -m pytest -q backend/tests/test_private_live.py backend/tests/test_operations.py | 4/4 | 4/4 | 4/4 |
| B5 · Học bổ sung | python -m pytest -q backend/tests/test_adaptation.py | 5/5 | 5/5 | 5/5 |
| B6 · Toàn bộ backend | python -m pytest -v backend/tests --tb=short | 48/48 · 86,46 s | 48/48 · 72,54 s | 48/48 · 74,99 s |
| Giao diện | npm --prefix frontend run typecheck và npm --prefix frontend run build | Đạt | Đạt | Đạt |
| Chrome | node runtime/qa/ui08.cjs · 5 trang × 3 độ rộng | 15/15 | 15/15 | 15/15 |
| Mô hình | python training/scripts/export_jetson_onnx.py --verify-pack | 4/4 | 4/4 | 4/4 |
| Cú pháp tại máy phát triển | bash -n trên từng tệp .sh trong deploy/jetson | 3/3 | 3/3 | 3/3 |

- B2 dùng tín hiệu tổng hợp 12 hình/giây, thử độ trễ 0, 2, 5 và 7,5 giây, hai phiếu gần nhau, khoảng trống và dừng sớm. Giải mã MP4 để kiểm tra thời lượng 15 giây và dấu thời gian giây 8, kể cả chuyển từ 1 lên 12 hình/giây. Clip thiếu không bù khung. Clip cũ giữ chính sách 6 giây. Mức thiếu có thể bị ảnh hưởng bởi nhịp nguồn, khoảng trống trên 1,15 giây được ghi riêng.
- B3 thử hai người, thay mã theo dõi, đường biên, mất và nối lại, đổi góc, vùng chồng, khôi phục, hết hạn mức vàng, phiếu té ngã và xô xát. B4 thử WSS bằng TestClient, từ chối HTTP, sai nguồn, mã cũ, hết hạn và thu hồi. B6 mở thêm phiên quan sát chung, dùng ảnh bàn cờ giả lập lỗi che mặt và kiểm tra ba ảnh cùng 180 khung MP4 đã che. Chưa định lượng tỷ lệ che trên người thật.
- Chrome chạy ở 375, 768 và 1440 px. Đăng nhập, tạo phiếu bỏ sót, nhận việc, chuyển bốn bước học, nhập điểm vùng cấm bằng bàn phím, lưu và phục hồi bản trước, đăng xuất. 45 lượt kiểm tra trang không ghi nhận lỗi JavaScript, HTTP lỗi, tràn ngang toàn trang hoặc vi phạm trong nhóm axe-core WCAG 2 A/AA và 2.1 AA đã quét. Kịch bản trình duyệt dùng khóa thử nên không đo được việc xem riêng bằng trình duyệt trên mạng trường.
- Lỗi phát hiện lúc phát triển gồm FFmpeg mới bỏ tùy chọn cũ và giới hạn độ sâu biểu thức thời gian, đồng hồ độ phân giải thấp làm mất ảnh đầu phiên riêng. Đã chọn tham số theo phiên bản, dùng biểu thức chia đôi và đồng hồ độ phân giải cao. Windows từng ngắt khi nạp PyTorch trong sandbox với mã 0xc0000008. Một số lượt CPU có cảnh báo dọn console của pyreadline3 khi thoát, mã thoát 0. Không dùng các lượt lỗi làm số liệu đạt.

Sau khi thêm hai bài kiểm tra học, chạy lại lệnh B2 với bản sao có trọng số pose .pt trên máy GTX 1650 ngoài sandbox. Cả ba lượt đạt 18/18 trong 23,31 s, 21,15 s và 25,33 s, mã thoát 0. Lỗi Windows không tái hiện ở ba lượt này. Không dùng các thời gian này để suy ra tốc độ Jetson.

## Phát trọn video mẫu

Chạy `python runtime/qa/replay08.py` ba lần với ONNX trên CPU và một vùng thử phủ cả khung hình. Mỗi lần tạo kho mới, phát từ đầu đến hết các tệp demo, đợi nén, kiểm tra loại phiếu, trạng thái che, hàng đợi gửi và thời lượng. Các tệp có người nên mỗi tệp phải cho một phiếu vùng cấm riêng. Cả ba lượt trả mã 0. Thời gian trong bảng gồm xử lý và đợi nén. Hai kịch bản cục bộ ui08.cjs và replay08.py cùng nhật ký nằm trong runtime/qa trên máy kiểm thử, ngoài Git.

| Clip | Cảnh báo hành vi lượt 1 | Lượt 2 | Lượt 3 | Phiếu vùng cấm |
|---|---|---|---|---|
| demo_fight_01.mp4 | Vàng · 15,89 s | Vàng · 15,86 s | Đỏ · 16,05 s | 1 mỗi lượt |
| demo_playful_01.mp4 | Không · 26,08 s | Không · 26,72 s | Vàng nhầm · 29,48 s | 1 mỗi lượt |
| demo_fall_01.mp4 | Đỏ té ngã · 23,70 s | Đỏ té ngã · 23,31 s | Đỏ té ngã · 25,53 s | 1 mỗi lượt |

**Bất cập còn thấy** · Cùng clip xô xát cho hai mức ưu tiên. Clip đùa giỡn có một lượt báo vàng nhầm. Cần kiểm tra lịch suy luận bất đồng bộ trên thiết bị đích và bộ tình huống độc lập, gồm cả vùng nhỏ, người khuất và đi sát ranh giới. Việc lặp cùng ba clip không đủ để ước lượng độ chính xác. Video xô xát gốc dài 5 giây nên bằng chứng thực là 5 giây và có nhãn thiếu đoạn. Không thể dựng đủ 15 giây từ nguồn này. Thử đủ 15 giây đã dùng khung tổng hợp có thời gian biết trước.

## Quyết định đưa lên Jetson

**Có thể chuyển sang bàn thử một camera. CHƯA KIỂM CHỨNG TRÊN JETSON.** Chưa đủ điều kiện kích hoạt cảnh báo tại trường. Máy phát triển chạy các clip trên CPU chậm hơn thời gian thực. Không có kết quả đo trên bo Jetson, chưa có bốn engine TensorRT trên máy này, chưa có xác nhận chạy liên tục 24 giờ, thử im lặng 7 ngày hay đối chiếu 14 ngày tại trường.

`python deploy/jetson/package_for_jetson.py` tạo gói và kiểm tra SHA-256 ba lần, mỗi lần mã thoát 0, 93 tệp, 125.403.864 byte, có 4 ONNX và giao diện tĩnh. Gói cuối ở `runtime/jetson_bundle/childwatch_jetson_runtime.tar.gz`. SHA-256 của gói cuối là `bc94084f5ff86801f48ebc05dba018ba86af51e5cddbbd70c1f3ae27e77b9d88`. Gói chỉ để thử, chưa có chữ ký phát hành. Không đưa gói, trọng số, kho dữ liệu hoặc ảnh lên GitHub.

Theo [quy trình bàn thử](../deploy/jetson/README.md), cần chạy Gate 1 ba lượt ở 25 W, đo độ trễ vùng cấm p95, thời gian giao thông báo, 12 hình/giây, RAM, nhiệt, độ ổn định khi mất mạng, hai phiên xem, mức che mặt, nén MP4 8 + 7 và phục hồi. Cần người vận hành thật thử giao diện, xác nhận hiểu ý nghĩa nút áp dụng và kiểm tra quyền trên mạng nội bộ của trường.
