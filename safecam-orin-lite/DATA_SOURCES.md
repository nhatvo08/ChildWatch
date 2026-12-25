# Nguồn dữ liệu cho đợt thử PC thứ hai

Phạm vi chỉ nghiên cứu cục bộ. Không phân phối video, không tái mã hóa video RWF, không đưa video hoặc trọng số lên Git. Điều kiện của [SMIIP Lab](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) được giữ nguyên. Kho của nhóm hiện ngừng cung cấp tệp do quyền riêng tư. [Bản sao A1mal](https://huggingface.co/datasets/A1mal/RWF-2000-Dataset/tree/643fe417947d4265fcfaef407332468709728aa8) cung cấp tệp AVI riêng. Mã băm kiểm tra tính toàn vẹn đối với bản sao. Không có xác nhận riêng của SMIIP về bản sao hay quyền thương mại.

[SCB](https://arxiv.org/abs/2304.02488) công bố nhãn cho ảnh. [SAV](https://github.com/Ritatanz/SAV) có danh sách nguồn và mốc trích đoạn, 758 liên kết đến Youku. Chưa có bản video lớp học được phép thu thập tự động. Theo lựa chọn của người dùng, 35 suất SAV được thay tạm bằng RWF NonFight, tổng cộng 60 NonFight và 50 Fight. Thiếu đại diện lớp học. Dự kiến thay 35 suất này khi có nguồn hợp lệ.

10 suất còn lại chọn từ [AIRTLab](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos), giáo dục và nghiên cứu. Chỉ dùng chuyển động cặp người, không gán nhãn phát hiện loại vật thể.

## Cách kiểm tra và giới hạn

Danh mục `configs/sources.v2.jsonl` giữ đường dẫn nguồn, mã SHA-256, nhóm, phạm vi, nhãn và phân chia của từng video. Mỗi tệp RWF đối chiếu với danh mục ở phiên bản đã ghim, loại nhóm có mã băm trùng. 5 khung ở 10%, 30%, 50%, 70% và 90% mỗi video được so theo cả pHash và dHash, ngưỡng Hamming cùng ≤ 3. Không phát hiện cặp gần trùng theo phép đo này. Chưa xác nhận độc lập người, buổi quay và hành lang.

Trong 120 góc quay AIRTLab có nhãn liên quan đến vật dụng, chọn 10 cảnh khác nguồn có thêm nhãn tương tác cơ thể, gồm 7 cảnh gậy và 3 cảnh đâm theo bảng nhãn. Kiểm tra khả năng thấy người tại 6 mốc, không xác nhận thủ công danh tính, vật cụ thể hay cặp thực hiện động tác. Cả 10 video vào tập train. Các tệp nghiên cứu bị loại khỏi luồng duyệt phản hồi.

## Thử hình học té ngã

10 video dùng tạm để hiệu chỉnh từ [Ekram Alam và cộng sự, GMDCSA-24 v2.1](https://zenodo.org/records/13354453), [bản nguồn đã ghim](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/tree/5abac7693229900cf80f722e878fbb119211fc1c), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `scripts.fall_smoke` đối chiếu mã blob trước khi chạy, đổi kích thước trong bộ nhớ, xóa bản tải tạm sau thử và chỉ lưu số sự kiện tại `runtime/data-v2/falls.json`. Không thêm thư mục video hoặc nhãn té ngã vào bộ dữ liệu bạo lực. Cần thử độc lập trên tình huống ngồi nhanh, cúi, chơi trên sàn, khuất người và té ngã tại góc camera dự kiến.
