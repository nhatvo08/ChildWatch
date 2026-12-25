# ChildWatch

ChildWatch hướng tới hỗ trợ giáo viên xem xét các tình huống xô xát hoặc bắt nạt qua camera nội bộ. Giáo viên xác minh từng sự việc. Dự án đang ở giai đoạn thiết kế.

**[Mở kế hoạch triển khai P00–P08](docs/superpowers/plans/2026-12-25-childwatch.md)** · **[Đọc quy trình nhận và bàn giao ca](AGENTS.md)**

## Kết quả kiểm tra tại `b224065`

Kho có năm tài liệu, chưa có ứng dụng, mã huấn luyện, trọng số, bộ kiểm thử hay cấu hình CI. Các số đo được ghi trong tài liệu cho R7000 không xác nhận hiệu năng Jetson. Chưa có bằng chứng nghiệm thu trên bo mạch đích trong kho.

**Việc đầu tiên của ca triển khai là P00.** Xác nhận thiết bị sẵn có, số camera và cự ly, nguồn dữ liệu được phép dùng, mã huấn luyện cùng trọng số DyadGCN-Lite. Ghi lại phần còn thiếu và người phụ trách trước khi chốt lịch.

| Mốc đề xuất theo bản Lite | Quyết định cần có |
| --- | --- |
| Tuần 1–2 · P00–P03 | Chọn cấu hình lab. Đo trực tiếp trên Jetson trước khi chốt số camera và FPS. |
| Tuần 3–5 · P04–P06 | Chạy từ luồng video thử đến sự kiện có ba ảnh đã che mặt. Kiểm tra mất kết nối và chế độ tắt thông báo. |
| Tuần 6–8 · P07 | Chạy 8 bài lab, gồm thử tải 72 giờ. Đối chiếu riêng các yêu cầu còn thiếu của bản đầy đủ. |
| Tuần 9–11 trở đi · P08 | Chỉ thử tại trường sau khi đủ điều kiện. Chạy tắt cảnh báo 14 ngày học và trình kết quả để phê duyệt. |

Lịch trên giả định có đủ thiết bị, dữ liệu và phê duyệt. Bản Lite là đề xuất khởi đầu. Cấu hình A và B đầy đủ có lộ trình riêng.

## Tra cứu tài liệu gốc

Có sáu liên kết trong quy trình Lite trỏ tới thư mục gốc thay vì `core/` ở các dòng 4–7 và 356–357. Bảng dưới dẫn thẳng đến từng tệp để giữ nguyên nội dung nguồn.

| Tài liệu | Dùng khi |
| --- | --- |
| [Quy trình SafeCam-Orin Lite](quy_trinh_tinh_gon.md) | Chuẩn bị 7 bước, 3 mốc nghiệm thu và cấu hình mẫu |
| [00 · Kiến trúc tổng thể](core/00_TONG_QUAN_KIEN_TRUC_PHAN_CUNG_VA_LUAN_DIEM_THUYET_PHUC.md) | So sánh phần cứng, số đo và rủi ro |
| [01 · Cấu hình A](core/01_KE_HOACH_TONG_THE_CAU_HINH_A_JETSON_ORIN_NANO.md) | Xem phương án Jetson đầy đủ và cấu trúc sự kiện JSON 2.0 |
| [02 · Cấu hình B](core/02_KE_HOACH_TONG_THE_CAU_HINH_B_R7000_VA_EDGE_SERVER.md) | Đánh giá R7000 và máy chủ biên khi cần nhiều camera hơn |
| [03 · Quy chuẩn và 12 bài nghiệm thu](core/03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md) | Đối chiếu dữ liệu, quyền riêng tư, vận hành và điều kiện bàn giao |

## Bàn giao ca lập kế hoạch

Toàn bộ công việc ở nhánh `docs/childwatch-implementation-plan`. Nhánh `main` chỉ nhận thay đổi qua yêu cầu hợp nhất.

| Commit | Nội dung |
| --- | --- |
| `70ff70b` | Sửa sáu đường dẫn trong tài liệu Lite. Đã hoàn tác ở commit kế tiếp. |
| `abd67b0` | Khôi phục nguyên văn tài liệu Lite. Cả năm tệp gốc khớp với `b224065`. |
| `daca3a3` | Thêm kế hoạch P00–P08, tiêu chí kiểm tra và mẫu commit cho từng bước. |

Dùng `git log -5 --format="%h %s%n%b"` để xem cả commit bàn giao chứa bảng này và các ca tiếp theo.
