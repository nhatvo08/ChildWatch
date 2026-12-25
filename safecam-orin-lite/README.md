# ChildWatch · Phòng thử nghiệm trên PC

Mã thử nghiệm cục bộ theo [quy trình Lite](../quy_trinh_tinh_gon.md) và [quy chuẩn nghiệm thu](../core/03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md). Người có thẩm quyền xác minh từng tình huống. Ứng dụng thử không đẩy cảnh báo ra bên ngoài, không thu âm và không định danh người trong video.

## Môi trường Windows

Cần trình điều khiển NVIDIA, GPU hỗ trợ bản PyTorch CUDA 12.8, PowerShell, Git for Windows có Git Bash và uv. Dùng Python 3.11 trong `.venv` ở gốc kho. Gói CUDA có dung lượng lớn, cần dự phòng cả dung lượng cho bộ nhớ đệm cài đặt và dữ liệu.

Máy đã thiết lập chỉ cần mở `start.cmd`. Các lệnh bên dưới dành cho việc tái lập thí nghiệm có quyền dùng nguồn. Trên máy khác, cần khôi phục riêng trọng số tham chiếu `models/checkpoints/airtlab.pt`, báo cáo `runtime/metrics.json`, hồ sơ chọn cảnh `runtime/data-v2/objects.json` và danh sách loại khỏi phản hồi `runtime/data-v2/excluded.txt` từ máy nghiên cứu được phép. Không sao chép kho tình huống của người dùng. Các tệp này không nằm trên Git.

Từ gốc dự án, chạy trong PowerShell. Đóng trình xem trước khi train lại. Lệnh train thay trọng số bản thử. Bỏ qua lệnh xuất không có `--candidate` nếu đã có gói tham chiếu. Chỉ chạy bước khôi phục khi được phép dùng các nguồn ghi trong [hồ sơ nguồn](DATA_SOURCES.md).

```powershell
Set-Location safecam-orin-lite
.\scripts\setup_pc.ps1
$py = '..\.venv\Scripts\python.exe'
& $py -m src.ops.lab
& $py -m src.ops.compatibility
& $py -m scripts.restore_pc
& $py -m src.temporal.dataset
& $py -m scripts.baseline
& $py -m src.temporal.train
& $py -m scripts.compare_pc
& $py -m src.temporal.feedback index
& $py -m scripts.export_pc
& $py -m scripts.export_pc --candidate
& $py -m scripts.benchmark_pc
& $py verify.py
.\start.cmd
```

Bộ cài tải [YOLO26s-Pose](https://github.com/ultralytics/assets/releases/tag/v8.4.0) và [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) từ nguồn chính thức rồi đối chiếu SHA-256. Đây là bản nghiên cứu. Rà soát riêng giấy phép mã, trọng số và dữ liệu trước khi thay đổi phạm vi sử dụng.

`verify.py` khám phá lại và chạy toàn bộ bộ kiểm thử năm lượt liên tiếp. Lỗi, bỏ qua kiểm thử hoặc không tìm thấy kiểm thử đều khiến lệnh thất bại. Mỗi lượt dùng cùng tiến trình để kiểm tra cả trạng thái còn sót lại. Trước khi commit, đối chiếu cả `git diff --exit-code b224065 -- core/ quy_trinh_tinh_gon.md` từ gốc kho. Chỉ đưa tệp mã, kiểm thử và tài liệu mới vào commit. Giữ dữ liệu, đồ thị khớp, khóa, mô hình và kết quả thực nghiệm trên máy được phép.

## Bộ dữ liệu v2

* `datasets/bao_luc` có 50 RWF Fight và 10 AIRTLab liên quan đến vật dụng. `datasets/khong_bao_luc` có 60 RWF NonFight, gồm 35 suất thay tạm cho SAV. Hiện thiếu video lớp học. Mỗi lớp có 42 video train, 9 chọn mô hình và 9 kiểm tra. `datasets/manifest.csv` lưu cách chia. Không tạo bản sao theo tập.
* `scripts.restore_pc` đối chiếu bộ sẵn có. Khi chưa có thư mục datasets, lệnh lấy đúng 120 video theo danh mục, kiểm tra mã băm, giải mã và so khung gần trùng trước khi dùng. Lệnh cũ `src.ingest.sources` dành cho giai đoạn AIRTLab đã kết thúc. Không chạy lại các lệnh thu thập cũ.
* Nhãn đến từ nguồn, ở mức video. Cặp có tương tác nổi bật được trích ở 10 fps với tối đa ba cửa sổ mỗi video. 97/120 video có cặp dùng được. Xem [hồ sơ mô hình](MODEL_CARD.md) để biết chi tiết. Mã kiểm tra `src.temporal.locked.verify_locked` dành cho đợt tự quay có đồng thuận và tách người, buổi quay, hành lang, nguồn và nền. Tập hiện tại chưa đạt Locked Test.

## Sử dụng trên máy đã thiết lập

Mở `start.cmd` trong thư mục này. Nhấn **Dùng video mẫu** hoặc **Mở video**, sau đó nhấn **Phát**. Theo yêu cầu thử trên PC, mặc định xem hình ảnh gốc không che mặt. Bật **Che mặt khi xem** để chỉ xem nền giảm chi tiết và ảnh xác minh đã che. Tắt **Hình ảnh video** để xem riêng khung xương. Nếu lớp che lỗi, bản lưu hiện ảnh đen. Không sử dụng video thật có người chưa đồng thuận.

Ở **Phân tích video**, chọn AIRTLab (mặc định) hoặc RWF + AIRTLab. Khi đổi mô hình hoặc bật **Theo dõi té ngã**, video sẽ phân tích lại từ đầu. Kênh F thử nghiệm dùng tư thế một người và thời gian nằm ngang ít nhất 1,5 giây. Khi nhận được gợi ý, người xem chọn **Có té ngã**, **Không té ngã** hoặc **Không chắc**. Các mục này không dùng để huấn luyện bạo lực.

Màn hình **Hiệu quả nhận diện** so sánh hai bản trên cùng video RWF. Chọn **Yêu cầu xác minh** để tính cả 18 video hoặc **Cảnh đủ dữ liệu cặp** để xem riêng 17 video có đủ đầu vào. Lựa chọn tại đây chỉ đổi báo cáo. Biểu đồ học bên dưới luôn thuộc bản thử. Dấu gạch ngang nghĩa là thiếu mẫu để tính. Điểm trực tiếp khi phát video không phải tỷ lệ đúng của mô hình.

1. Khi vượt ngưỡng, ứng dụng báo đang kiểm tra thêm. Sau kiểm chứng, xem **Cần xác minh**. Tình huống ưu tiên cao tạm dừng phát, nhật ký vàng không phát còi. Dùng **Báo bỏ sót** và chọn cặp nếu quan sát được tình huống bỏ qua.
2. Kiểm tra ba ảnh với khung đánh dấu cặp, chọn **Có bạo lực**, **Không có bạo lực** hoặc **Không chắc**. **Đã xem** chỉ ghi nhận đã mở. Không phản hồi sẽ không tạo nhãn.
3. Vào **Xác minh → Lịch sử**, chọn sự kiện rõ ràng, duyệt quyền và đúng cặp trước khi **Duyệt mẫu**. Dùng **Thu hồi** để loại mẫu. Các tệp nguồn nghiên cứu đã lập chỉ mục bị chặn. Video đổi mã hoặc cắt lại vẫn cần người kiểm tra nguồn.
4. Dữ liệu tình huống và khung xương nằm trong SQLite với nội dung mã hóa Windows DPAPI theo tài khoản. Mã mục và thời hạn là metadata. Hết hạn 14 ngày, dọn lúc mở hoặc khi app chạy, kể cả ứng viên cục bộ. Không lưu video gốc vào hàng đợi. Ảnh xem gốc chỉ ở RAM cho tối đa 32 sự kiện gần nhất của video đang mở, xóa khi đóng hoặc nạp lại video. Ảnh đọc lại từ kho đều đã qua lớp che. Nguồn có sẵn trên máy vẫn do người dùng quản lý.
5. Khi đã có cả hai lớp và được phép thử, `python -m src.temporal.feedback candidate` chỉ tinh chỉnh lớp cuối của bản mặc định với dữ liệu nền từ tập train v2. Ứng viên mã hóa riêng, chưa được kích hoạt. Bản PC chưa vận hành học lại cấp 2 hay tự triển khai. Chính sách so sánh Bộ Vàng trong mã chỉ là điều kiện tối thiểu.

## Bố trí theo mục 6.1

* `configs/` có mẫu Orin theo mục 6.2, vùng loại trừ trống và cấu hình MediaMTX cục bộ chưa nối camera. PC đọc config.pc_lab.yaml và đối chiếu cấu hình Orin khi xuất. `models/onnx/` có ba mô hình, SHA256SUMS, manifest và bản sao [hồ sơ mô hình](MODEL_CARD.md). `models/trt/` để trống cho Jetson.
* `src/ingest/` đọc nguồn và đệm ảnh. `src/perception/` nhận dạng khớp, theo dõi và chọn cặp. `src/temporal/` xây dữ liệu, huấn luyện, kiểm chứng và quản lý phản hồi. `src/privacy/` che mặt. `src/notify/` xác minh và lưu hàng đợi. `src/ops/` quản lý môi trường và giao diện.
* `scripts/` chứa công cụ PC. `deploy/systemd/` dành cho Orin. Đã chuẩn bị script đo TensorRT. Cài đặt Jetson, LT-01…08 và dịch vụ thực địa chưa được triển khai.
* PC dùng thêm `datasets/`, `runtime/`, `models/pretrained/`, `models/checkpoints/` và `tests/`. Máy mới cần cả các tệp tham chiếu kể trên. Chạy lại train có thể thay checkpoint nghiên cứu. Đóng trình xem trước khi train lại hoặc xuất lại mô hình.

## Kiểm tra gói trên PC và Jetson

Gói thử là `models/onnx/rwf-air-v2/`. Cờ `release=false` giữ phạm vi thử nghiệm. Chuẩn bị có kiểm soát trong phòng lab, không sao chép dữ liệu cá nhân lên bo mạch. Trên PC, từ Git Bash ở thư mục này, chạy `bash scripts/02_build_trt_engines.sh --check-candidate`. Dùng `--check` cho gói cũ. SHA-256 đối chiếu với danh mục đi kèm. Cần đối chiếu danh mục với bản gốc được tin cậy khi chuyển máy.

Trên Orin, giữ nguyên thư mục con `/opt/safecam/models/onnx/rwf-air-v2/` cho gói thử và đặt script tại `/opt/safecam/scripts/`. Chỉ khi được phép thử phần cứng, xác nhận chế độ 25 W theo SOP-03, rồi chạy `bash scripts/02_build_trt_engines.sh --benchmark-candidate-25w`. Chế độ `--benchmark-25w` dành riêng cho gói tham chiếu ở thư mục cha. Các tùy chọn đo theo [trtexec của NVIDIA](https://github.com/NVIDIA/TensorRT/blob/release/10.3/samples/common/sampleOptions.cpp). Script lưu riêng từng lần đo ở `models/trt/gate1-*`, không cài engine vào dịch vụ.

Trước khi chốt số camera, cần đo lô 1/2/3, kiểm tra 100 đầu vào thật giữa ONNX và TensorRT (độ lệch Pose dưới 1–2 px, xác suất Dyad dưới 0,01) và kiểm tra ngân sách `FPS × p95_Pose(B) + 6 × p95_Dyad(1) ≤ 700 ms/s`. Đối chiếu RAM, nhiệt, các điều kiện thử dài hạn và nghiệm thu theo quy trình gốc. Không có engine nào được tạo trên PC.

## Phạm vi số đo

Kết quả nằm tại `runtime/data-v2/`. Xem `comparison.json` cho hai cách đánh giá, `fit.json` cho các vòng học và `benchmark.json` cho tốc độ xử lý hai video mẫu qua giao diện, bỏ khung khởi động. Tốc độ xử lý là công suất đo khi tiến từng khung liên tục. Video RWF nguồn dài 5 giây ở 10 fps. Chạy lại hiệu chỉnh té ngã bằng `python -m scripts.fall_smoke` nếu có quyền tải nguồn tạm. Đây là phép thử riêng, không nằm trong 5 lượt kiểm thử phần mềm ngoại tuyến.


Chạy lại trên chính thiết bị đích khi đổi GPU. Kết quả PC không xác nhận hiệu năng Jetson. Số camera tại hiện trường phụ thuộc kết quả Gate 1. Các bước thử lab, hồ sơ dữ liệu và 14 ngày học Shadow Mode vẫn phải tuân theo tài liệu gốc.
