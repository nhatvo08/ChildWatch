# ChildWatch · Phòng thử nghiệm trên PC

Mã thử nghiệm cục bộ theo [quy trình Lite](../quy_trinh_tinh_gon.md) và [quy chuẩn nghiệm thu](../core/03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md). Người có thẩm quyền xác minh từng tình huống. Ứng dụng thử không đẩy cảnh báo ra bên ngoài, không thu âm và không định danh người trong video.

## Môi trường Windows

Cần trình điều khiển NVIDIA, GPU hỗ trợ bản PyTorch CUDA 12.8, PowerShell và uv. Dùng Python 3.11 trong `.venv` ở gốc kho. Gói CUDA có dung lượng lớn, cần dự phòng cả dung lượng cho bộ nhớ đệm cài đặt và dữ liệu.

Từ gốc dự án, chạy các lệnh sau trong PowerShell.

```powershell
Set-Location safecam-orin-lite
.\setup_pc.ps1
$py = '..\.venv\Scripts\python.exe'
& $py -m src.lab
& $py verify.py
```

Bộ cài tải [YOLO26s-Pose](https://github.com/ultralytics/assets/releases/tag/v8.4.0) và [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) từ nguồn chính thức rồi đối chiếu SHA-256. Đây là bản nghiên cứu. Rà soát riêng giấy phép mã, trọng số và dữ liệu trước khi thay đổi phạm vi sử dụng.

`verify.py` khám phá lại và chạy toàn bộ bộ kiểm thử năm lượt liên tiếp. Lỗi, bỏ qua kiểm thử hoặc không tìm thấy kiểm thử đều khiến lệnh thất bại. Mỗi lượt dùng cùng tiến trình để kiểm tra cả trạng thái còn sót lại. Trước khi commit, đối chiếu cả `git diff --exit-code b224065 -- core/ quy_trinh_tinh_gon.md` từ gốc kho. Chỉ đưa tệp mã, kiểm thử và tài liệu mới vào commit. Giữ dữ liệu, đồ thị khớp, khóa, mô hình và kết quả thực nghiệm trên máy được phép.

## Phạm vi số đo

Chạy lại trên chính thiết bị đích khi đổi GPU. Kết quả PC không xác nhận hiệu năng Jetson. Số camera tại hiện trường phụ thuộc kết quả Gate 1. Các bước thử lab, hồ sơ dữ liệu và 14 ngày học Shadow Mode vẫn phải tuân theo tài liệu gốc.
