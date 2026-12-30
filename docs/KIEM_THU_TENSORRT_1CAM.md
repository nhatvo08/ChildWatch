# Kiểm tra TensorRT cho ChildWatch một camera

**ĐÃ ĐO THẬT trên Windows, GTX 1650, TensorRT 10.8.0.43, CUDA 12. CHƯA KIỂM CHỨNG TRÊN JETSON.**

Bản này đủ để chuyển sang bàn thử Jetson. Chưa cho phép dùng thay người trực hoặc bật cảnh báo chính thức ở trường. Xem [quy trình lắp máy và thử camera](QUY_TRINH_JETSON_1CAM.md).

## 1. Thực thi trong ứng dụng

Dịch vụ Jetson nạp trực tiếp bốn engine qua TensorRT. Đầu vào và đầu ra ứng dụng dùng float32. Các lớp tăng tốc dùng FP16 kết hợp với lớp FP32. Kết quả dưới đây đếm lớp tính toán có cả đầu vào và đầu ra FP16 theo [Engine Inspector](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1030/api/python_api/infer/Core/EngineInspector.html). Không tính các lớp chỉ đổi định dạng. Cách đo này không xác định độ chính xác của từng phép tích lũy. Số lớp có thể đổi khi dựng lại.

| Mô hình | Vai trò | Lớp FP16 trên GTX 1650 | Số lượt chạy ở ba clip đầu tiên sau giải nén |
|---|---|---:|---:|
| Pose | Phát hiện người và 17 điểm khớp | 87 | 49 / 55 / 66 |
| DyadGCN-Lite | Phân tích cặp người | 21 | 44 / 300 / 98 |
| VideoMAE-v2-Small | Phân tích chuỗi 16 khung | 36 | 8 / 40 / 42 |
| YuNet | Định vị mặt để che | 3 | 51 / 57 / 68 |

Ba cột số trong ô cuối lần lượt ứng với demo_fight_01, demo_playful_01 và demo_playful_02. Dùng FastAPI TestClient và luồng video tệp trong thư mục riêng. Nạp engine dành cho GTX 1650 vào bản giải nén để thử. Đọc MJPEG và so chênh lệch bộ đếm trước và sau từng clip. Khởi động chưa có mô hình nào được ghi nhận thực thi trên luồng. Sau mỗi clip, cả bốn đều có lượt xử lý mới, không có lỗi TensorRT. Số lần suy luận có thể thay đổi vì nhánh video chạy bất đồng bộ.

**Lỗi đã tái hiện và khắc phục.** Lần đầu dùng cờ cho phép FP16, engine VideoMAE có dung lượng 91.525.844 byte và không có lớp tính toán FP16 được xác minh. Bộ kiểm tra đã từ chối. Sau khi buộc dùng FP16 cho phép nhân ma trận với trọng số hai chiều, engine còn 49.242.572 byte và qua kiểm tra. Các phép chuẩn hóa, tính điểm chú ý và softmax vẫn được TensorRT chọn độ chính xác. YuNet nhận BGR 640 × 640, có 12 đầu ra. Đã sửa sai khác khi loại khung trùng theo quy tắc tọa độ nguyên của [OpenCV](https://raw.githubusercontent.com/opencv/opencv/4.x/modules/objdetect/src/face_detect.cpp).

## 2. Đối chiếu với bản ONNX trên CPU

- Dùng 3 clip demo_fight và 3 clip demo_playful có hậu tố 01, 02, 03. Mỗi clip lấy đều 12 khung và đưa về 672 × 384. Với mỗi hộp tham chiếu CPU, tìm một hộp GPU có tỷ lệ giao trên hợp ít nhất 0,5. Đã tìm được hộp tương ứng cho 195/195 hộp mặt và 136/136 hộp người. Không bắt buộc ghép một đối một. Không có nhãn chuẩn độc lập, nên không thể suy ra tỷ lệ che mặt hay độ chính xác ngoài thực địa.
- Khớp tư thế theo hộp giao nhiều nhất, so tọa độ điểm có độ tin cậy trên 0,5 ở cả hai bản. Sai lệch tuyệt đối lớn nhất 1,465 pixel. Giá trị phân vị 95 theo từng clip từ 0,161 đến 0,331 pixel.
- So xác suất trên cùng dữ liệu đầu vào của cặp đầu tiên đủ điều kiện ở mỗi clip. Sai lệch lớn nhất của DyadGCN là 0,000075 và của VideoMAE là 0,003654, dưới 0,01 trên bốn cặp đo được. Đã làm tròn lên. Hai clip demo_fight_02 và demo_fight_03 chưa giữ được cùng cặp đủ 16 khung liên tiếp trong bài thử độc lập nên không chấm hai nhánh này. Cần kiểm tra thêm theo dõi cặp với cảnh bị che khuất. Đây không phải phép chấm lại tập kiểm thử khóa.
- Chạy ba lần công cụ thử độc lập với demo_fight_01 trên GPU. Mỗi lượt dùng 37 khung, 59 lượt phát hiện người, 66 lượt phát hiện mặt và có kết quả hợp nhất. Trên CPU, phép thử dùng 36 khung để có cặp phù hợp. Thời điểm phát hiện có thể thay đổi sau chuyển đổi.

## 3. Kết quả sau sửa cuối

| Phép thử | Kết quả |
|---|---|
| Backend, gồm lỗi đầu vào, mã băm, bảo vệ khuôn mặt, nhận diện và giao diện vận hành | 57/57 × 3 lượt. Thời gian 89,03 / 88,81 / 91,80 giây |
| Dựng giao diện Next.js, kiểm tra ONNX, kiểm tra cú pháp script và lệnh trong hướng dẫn | Mỗi bước đạt 3/3 |
| Đóng gói và mở lại kiểm tra archive | 3/3. Gói cuối có 97 tệp, 125.407.945 byte, không chứa engine Windows |
| Giải nén mới, mở ứng dụng bằng engine Windows, phát trọn ba video mỗi lượt | 3/3 lượt ghi nhận cả bốn engine đã suy luận trên mỗi clip, có luồng hình và thông tin /health |
| demo_fight_01 | 3/3 lượt có phiếu đỏ xô xát |
| demo_playful_01 | **3/3 lượt có phiếu vàng nhầm**, chưa đạt mục tiêu giảm báo nhầm |
| demo_playful_02 | 3/3 lượt không phát phiếu |

Các lượt lặp đo khả năng tái hiện trên cùng mẫu. Chưa có cơ sở để tính tỷ lệ phát hiện hay báo nhầm tổng quát. Tách lỗi gợi ý vàng khỏi kết quả kiểm tra thực thi FP16. Không điều chỉnh ngưỡng theo clip demo. Cần đánh giá trên tập độc lập và quan sát im lặng tại trường.

**Lưu ý gói bàn giao:** Biên bản này ghi kết quả đo TensorRT 10.8 trên GTX 1650 tại mốc 57/57 bài kiểm thử backend (gói thử thời điểm đó có SHA-256 `c5652be2ec993b9ce624b4fa6abc3e3daebe61b0ea50f16674bc08528f93cd3a`, đã dọn khỏi `runtime/`). Trước khi chuyển lên Jetson, luôn dựng lại gói mới bằng `deploy/jetson/package_for_jetson.py` và đối chiếu đúng `SHA256SUMS` vừa tạo. Mã nguồn nằm trên GitHub, trọng số và tệp video giữ nội bộ.

## 4. Điều kiện đi tiếp

Dựng lại engine trên Jetson, chạy thử độc lập ba lần bằng `python -m deploy.jetson.check_fp16_clip` kèm đường dẫn clip phù hợp. Kiểm tra lại trên camera RTSP với NVDEC, giờ đồng bộ, quyền tài khoản, hình che mặt, độ trễ vùng cấm, thời lượng clip, thông báo và tự nối lại. Chạy cổng nghiệm thu sau mỗi vòng và đo 24 giờ ở 25 W. Chỉ nghiệm thu khi có kết quả thực tế trên thiết bị, đủ kiểm tra phát hành và theo dõi tại trường. Bản thử chưa ký.
