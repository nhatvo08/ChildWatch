# Quy trình làm việc và bàn giao ca ChildWatch

## Phạm vi

- Dùng duy nhất nhánh phụ `docs/childwatch-implementation-plan`. Không tạo nhánh phụ khác, commit hoặc đẩy trực tiếp lên `main`. Chỉ đề nghị hợp nhất vào `main` qua PR.
- Giữ nguyên năm tài liệu ở mốc `b224065`, gồm `quy_trinh_tinh_gon.md` và bốn tệp trong `core/`. Ghi phát hiện và đề xuất trong tệp mới, kể cả khi phát hiện đường dẫn sai.
- Không sửa lại lịch sử đã chia sẻ, không ép đẩy, không tự xóa, cất tạm hoặc ghi đè phần việc của ca trước.

## Nhận ca

1. Chạy các lệnh đọc trạng thái trước khi sửa tệp.

   ```sh
   git status --short --branch
   git branch --show-current
   git fetch origin
   git log -5 --format="%h %s%n%b" origin/docs/childwatch-implementation-plan
   ```

2. Nếu có thay đổi chưa commit, kiểm tra `git diff`, `git diff --cached` và tệp chưa theo dõi. Giữ nguyên phần chưa rõ chủ sở hữu. Khi cây làm việc sạch, chuyển về nhánh đã có bằng `git switch docs/childwatch-implementation-plan` nếu cần.
3. Chạy `git rev-list --left-right --count HEAD...origin/docs/childwatch-implementation-plan`. Hai số lần lượt là số commit chỉ có tại máy và chỉ có trên GitHub. Nếu chỉ phía GitHub có commit mới, chạy `git merge --ff-only origin/docs/childwatch-implementation-plan`. Nếu hai bên đều có thay đổi, đối chiếu bằng `git log --left-right --oneline HEAD...origin/docs/childwatch-implementation-plan` và thống nhất cách giữ cả hai phần trước khi tiếp tục.
4. Đọc [kế hoạch P00–P08](docs/superpowers/plans/2026-12-25-childwatch.md) và nội dung PR đang mở. Xác định commit bàn giao, việc còn dở, người đang xử lý và tệp sẽ sửa. Mỗi thời điểm chỉ một ca ghi lên nhánh. Tránh đưa việc mới ngoài phạm vi vào PR đang chờ duyệt.

## Kết ca

1. Chạy kiểm thử của bước đang làm. Ghi rõ mục nào chưa chạy và lý do. Chỉ đưa từng tệp của ca vào vùng chờ commit bằng `git add -- <đường-dẫn>`, sau đó kiểm tra lại.

   ```sh
   git diff --cached --stat
   git diff --cached --check
   git diff --cached
   git diff --exit-code b224065 -- core/ quy_trinh_tinh_gon.md
   ```

   Lệnh cuối phải trả mã 0 và không in khác biệt. Nếu có khác biệt, tìm nguyên nhân và bảo toàn phần việc chưa bàn giao.

2. Mỗi commit giải quyết một việc. Tiêu đề ghi phạm vi, mã bước và kết quả. Thân commit ghi cách kiểm tra, phần còn thiếu và việc tiếp theo. Ví dụ cho ca P00 sau khi đã chạy kiểm thử thành công.

   ```text
   chore(lab): P00 kiểm tra cấu hình thử nghiệm an toàn

   Từ chối cấu hình bật thu âm hoặc gửi cảnh báo thật trong lab.
   Đã chạy python -m pytest -q tests/test_config.py, cả hai kiểm thử đạt.
   Chưa đo Jetson. Ca tiếp theo kiểm tra NVMe, RTC và nguồn ở P01.
   ```

3. Trước khi đẩy, chạy lại `git fetch origin` và kiểm tra khác biệt như lúc nhận ca. Nếu chỉ có commit mới tại máy, dùng `git push origin HEAD:refs/heads/docs/childwatch-implementation-plan` khi đã được giao đẩy thay đổi. Nếu Git từ chối vì ca khác vừa đẩy, đọc lại lịch sử, không dùng `--force`.
4. Bàn giao mã từ `git rev-parse --short HEAD`, đường dẫn PR, kết quả kiểm thử, việc chưa xong và phạm vi ca kế tiếp. Kiểm tra `git status --short --branch` và xác nhận mã commit trên GitHub trùng với bản đã bàn giao.
