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
& $py -m src.sources
& $py -m src.dataset
& $py verify.py
```

Bộ cài tải [YOLO26s-Pose](https://github.com/ultralytics/assets/releases/tag/v8.4.0) và [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) từ nguồn chính thức rồi đối chiếu SHA-256. Đây là bản nghiên cứu. Rà soát riêng giấy phép mã, trọng số và dữ liệu trước khi thay đổi phạm vi sử dụng.

`verify.py` khám phá lại và chạy toàn bộ bộ kiểm thử năm lượt liên tiếp. Lỗi, bỏ qua kiểm thử hoặc không tìm thấy kiểm thử đều khiến lệnh thất bại. Mỗi lượt dùng cùng tiến trình để kiểm tra cả trạng thái còn sót lại. Trước khi commit, đối chiếu cả `git diff --exit-code b224065 -- core/ quy_trinh_tinh_gon.md` từ gốc kho. Chỉ đưa tệp mã, kiểm thử và tài liệu mới vào commit. Giữ dữ liệu, đồ thị khớp, khóa, mô hình và kết quả thực nghiệm trên máy được phép.

## Dữ liệu thử ở bước 06

Chỉ chạy `src.sources` khi được phép sử dụng [AIRTLab](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos/tree/1f7747e104301ccaa82ef5a2f6804b51ced1c398) cho giáo dục hoặc nghiên cứu. Kho này thuộc nhóm B. Lệnh lấy 350 video cùng hai bảng nhãn rồi đối chiếu mã blob của từng tệp. Không đưa dữ liệu hay trọng số học từ nhóm B vào sản phẩm thương mại.

* Bỏ cảnh có nhãn gậy, súng hoặc đâm. Phân tích tối đa 4 giây giữa clip ở 10 fps. Giữ tối đa ba cửa sổ cách nhau tối thiểu 0,5 giây quanh cặp có tương tác nổi bật. Bỏ clip thiếu quan sát hoặc có hai cặp gần ngang điểm. Nhãn từ CSV chỉ đúng ở mức cảnh, có thể sai khi gán cho cặp.
* Hai góc máy dùng chung mã cảnh. Gộp thêm cảnh gần trùng ở ba mốc 20%, 50%, 80% theo pHash và dHash với khoảng cách Hamming cùng ≤ 3. Chia theo nhóm với seed 731, tỷ lệ dự kiến 70/15/15. Nhật ký có trong `datasets/derived/airtlab.json`. Thay đổi phép trích xuất hoặc nguồn thì dùng phiên bản bộ nhớ đệm mới.
* AIRTLab thiếu mã diễn viên và hành lang độc lập. Chỉ dùng phép chia này để thử kỹ thuật. Hàm `src.locked.verify_locked` chặn dữ liệu tự quay thiếu đồng thuận, metadata hoặc trùng nhóm người, buổi quay, hành lang, nguồn hay khung nền giữa các tập. Chưa có Locked Test đạt quy trình.
* Hai đoạn đối chiếu tùy chọn trong `src.external` từ [BEHAVE Interactions](https://groups.inf.ed.ac.uk/vision/DATASETS/BEHAVEDATA/INTERACTIONS/) dùng nhãn mức cảnh trong markup.txt. Đặt 1-11200.avi và 35450-47160.avi trong datasets/raw khi có quyền dùng. Không dùng để train hay lựa chọn ngưỡng.

## Phạm vi số đo

Chạy lại trên chính thiết bị đích khi đổi GPU. Kết quả PC không xác nhận hiệu năng Jetson. Số camera tại hiện trường phụ thuộc kết quả Gate 1. Các bước thử lab, hồ sơ dữ liệu và 14 ngày học Shadow Mode vẫn phải tuân theo tài liệu gốc.
