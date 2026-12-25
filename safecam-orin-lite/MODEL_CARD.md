# ChildWatch PC · Hồ sơ mô hình nghiên cứu

## Mục đích và giới hạn

Bản thử trên video cục bộ do người dùng chọn. Một cặp ID là hai vệt theo dõi tạm thời. Các lớp normal_play và fight_bullying tạo tín hiệu xếp thứ tự cho người xác minh. Không dùng kết quả để kỷ luật, xác định danh tính hay tự đưa ra kết luận. Không đẩy sự kiện ra ngoài. Không có âm thanh.

## Thành phần và nguồn

| Tệp ONNX | Đầu vào | Đầu ra và nguồn |
|---|---|---|
| pose_672x384.onnx | RGB float32 N×3×384×672, chia 255 | N×56×5292 trước NMS, xywh, điểm người, 17 bộ x, y, c. [Ultralytics YOLO26s-Pose](https://github.com/ultralytics/assets/releases/tag/v8.4.0), cần rà soát điều kiện AGPL-3.0 hoặc giấy phép doanh nghiệp |
| dyadgcn_lite.onnx | N×7×48×17×2 | Hai logits. Mạng tự xây 1.632.912 tham số, bản thử dùng RWF-2000 và [AIRTLab](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos), nhóm B, chỉ nghiên cứu và giáo dục |
| yunet_mit.onnx | OpenCV FaceDetectorYN | Vị trí khuôn mặt để che, [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), MIT. Tệp gốc ONNX kiểm tra SHA-256 và onnx.checker |

Pose và Dyad dùng opset 17, batch động đã thử 1/2/3. Gói thử dùng onnxsim để rút gọn Pose. Gói tham chiếu cũ dùng onnxslim. Đối chiếu cả tọa độ Pose đã quy về tỷ lệ ảnh, điểm tin cậy và logits Dyad. Giữ nguyên quy ước đơn vị khi so sánh. Chạy PC bằng PyTorch FP32 do GTX 1650 mất phát hiện khi thử lô FP16. Không suy diễn sang TensorRT.

## Bản thử RWF + AIRTLab trên PC

Xem [nguồn và giới hạn](DATA_SOURCES.md). Chỉ dùng cho nghiên cứu tại chỗ. Gói `models/onnx/rwf-air-v2` mang cờ `release=false`. Trọng số và báo cáo cũ được giữ để so sánh. Không thay mô hình đang dùng khi huấn luyện xong.

Bộ 120 video có 60 video mỗi lớp. Chia 84/18/18 theo nguồn. Có 97 video tạo được cặp đủ dữ liệu, tương ứng 162/33/40 cửa sổ của 65/15/17 video. 23 video thiếu cặp có thể gây sai lệch khi chỉ đánh giá phân loại. Huấn luyện DyadGCN-Lite từ đầu trên khung xương bằng AdamW, LR 0,001 giảm cosine, batch 16, seed 731. Chọn vòng 9/24 theo độ chính xác cân bằng trên tập chọn mô hình, sau đó ưu tiên F1. Ngưỡng 0,5. Tập thử chỉ gồm RWF, chưa tách được mọi người và bối cảnh. Không có video lớp học.

| Phép đo theo video | Đúng | Báo đúng | Không báo đúng | Báo nhầm | Bỏ sót | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Đề nghị xác minh, cả hai bản | 11/18 | 6 | 5 | 4 | 3 | 60,0% | 66,7% | 63,2% |
| Trung bình điểm các cửa sổ, bản thử | 8/17 | 7 | 1 | 8 | 1 | 46,7% | 87,5% | 60,9% |
| Trung bình điểm các cửa sổ, bản cũ | 9/17 | 6 | 3 | 6 | 2 | 50,0% | 75,0% | 60,0% |

Dòng đầu xét mỗi video có tạo ít nhất một mục cần xác minh trước lọc trùng và hạn mức hay không, gồm cả video thiếu cặp. Chỉ đối chiếu nhãn nguồn. Một đề nghị xem lại không phải kết luận về người xuất hiện trong video. Chưa đủ cơ sở nâng bản thử làm mặc định.

Kênh F dùng hình học, mặc định tắt. Trên 10 mẫu hiệu chỉnh GMDCSA-24, phát hiện 3/5 cảnh ngã và báo nhầm 0/5 cảnh sinh hoạt. Bỏ sót có thể xảy ra khi khớp bị che hoặc mất mã theo dõi. Không gộp vào phép đo bạo lực. Kênh W tắt, các cảnh dùng vật dụng không tạo bộ nhận diện hung khí.

## Lần train AIRTLab trước khi thay dữ liệu

GPU NVIDIA GTX 1650 4095 MiB. AdamW, LR 0,001 giảm cosine, batch 16, dropout 0,3, seed 731. Dừng sau 15 vòng không cải thiện F1 validation theo cảnh. Chọn vòng 3 trong 18. Dữ liệu có 403 cửa sổ trên 94 cảnh còn cặp hợp lệ. Các clip đa người, ngắn, xa và bị khuất có nguy cơ bị loại có hệ thống. Kết quả dưới đây chỉ đo phân loại trên các mẫu giữ lại, tại ngưỡng 0,5.

| Đơn vị test | TP | TN | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 15 cảnh, lấy trung bình điểm | 6 | 4 | 4 | 1 | 60,0% | 85,7% | 70,6% |
| 66 cửa sổ | 24 | 18 | 17 | 7 | 58,5% | 77,4% | 66,7% |

Thiếu dữ liệu tự quay độc lập theo người, hành lang và buổi quay. Tập thử này chưa đo được bắt nạt, tính công bằng, độ che mặt, độ ổn định dài hạn hay số báo nhầm mỗi giờ. Đoạn Fight 41899–41999 trong BEHAVE không tạo được cặp ở độ phân giải này. Cần đánh giá lại khả năng nhận người nhỏ và xa trước khi thử ngoài phòng lab.

## Kiểm soát thay đổi

Chỉ người dùng xác minh nhãn. Tập phản hồi cục bộ có phiên bản riêng, không tham gia chia tập AIRTLab, không tự huấn luyện và không tự thay trọng số. Cần dữ liệu nhóm A, bộ kiểm thử khóa độc lập và các cổng nghiệm thu trong quy trình gốc trước khi sử dụng thực tế. Cấm chuyển mô hình train nhóm B sang thương mại. Chưa có bản phát hành Jetson.
