# ChildWatch v2 · Đặc tả chức năng bổ sung

Phạm vi hiện tại là 1 camera trên Jetson Orin Nano 8 GB. Giữ nguyên dữ liệu, mô hình và ngưỡng ban đầu. Việc thu mẫu diễn ra dần trong khi giám sát. Các chỉ tiêu trong tài liệu là mục tiêu nghiệm thu.

**48 mục công việc thuộc 21 chức năng trong phạm vi · 12 bài nghiệm thu · 2 chức năng loại trừ**

- **P0 · Trước khi dùng dữ liệu trường** (12 mục)
- **P1 · Hoàn thiện để nghiệm thu** (32 mục)
- **P2 · Mở rộng có điều kiện** (4 mục)

[Xem 20 yêu cầu tự học theo môi trường, TH01 đến TH20](#cn22-tự-học-theo-môi-trường)

## Ví dụ minh họa một ca trực

**08:00:00 · Phát hiện tại hành lang**

Ghi mốc bắt đầu. Máy trực mở được ba ảnh che mặt trước khi clip hoàn tất. Thông báo chỉ ghi “Cần giáo viên xác minh tại hành lang”.

**08:00:35 · Giám thị bấm “Đã nhận”**

Lưu người nhận và thời gian phản hồi 35 giây. Dừng nhắc dự phòng. Số ca chờ kết luận là 1, số ca đã xác nhận vẫn là 0.

**08:04:00 · Giám thị chọn “Đùa giỡn”**

Chuyển đúng phiếu sang lịch sử. Số ca chờ kết luận còn 0, nhóm đùa giỡn tăng 1. Không cộng vào sự cố thật.

**Nhánh khác · Không có người nhận**

Nếu hết 60 giây sau khi phát cảnh báo mà chưa ai nhận, chuyển cùng phiếu cho dự phòng. Nếu người nhận chọn “Không chắc”, chuyển duyệt tiếp và chưa tạo nhãn học lại.

## Trình tự bàn giao

**Trước khi dùng dữ liệu trường**

Xử lý các lỗi P0, kiểm tra quyền truy cập, giới hạn nơi gửi dữ liệu, chế độ im lặng và hoàn tất hồ sơ. Tất cả thử nghiệm ban đầu dùng dữ liệu được phép trong môi trường tách biệt.

**Trước khi chạy thử tại trường**

Hoàn thiện luồng trực ban và các hạng mục P1 liên quan, có biên bản thiết bị TC-12 và kết quả TC-01 đến TC-10 áp dụng cho bản thử. Các mục phát hành hoặc học lại chỉ áp dụng khi sử dụng tính năng tương ứng.

**Trước khi bật cảnh báo**

Đối chiếu 14 ngày học, chốt số báo giả, số ca bỏ sót và phê duyệt của trường theo TC-11. Không tự bật theo lịch.

**Các đợt tiếp theo**

Tách riêng giao diện vẽ vùng, học lại và phát hành thương mại. Khi thay mô hình, kiểm định và chạy im lặng 7 ngày theo CN22.3.

## 1. Quyền truy cập và dữ liệu

Ai được xem hình, ai được kết luận, dữ liệu được giữ ở đâu và đến khi nào.

### CN01.1 · Đăng nhập và kết thúc phiên

**P0** · Sửa lỗi · US12 PCN13 TC-08

- **Người dùng và tình huống**
  Giáo viên, ban giám hiệu (BGH) và quản trị viên mở hệ thống trên máy tính hoặc điện thoại. Quản trị viên xác thực thêm một bước.
- **Đầu ra**
  Màn hình hiện người dùng, vai trò và khu vực được cấp. Cùng một phiên đăng nhập mở được video trực tiếp, thông báo, ảnh và clip hợp lệ. Hết phiên thì ẩn hình và yêu cầu đăng nhập lại.
- **Điều kiện đạt**
  Đăng nhập khi bật xác thực, xem được camera và ảnh đúng quyền. Sau khi đăng xuất, liên kết cũ không mở được ảnh, clip hoặc luồng trực tiếp. Không đặt token dài hạn trong URL.

### CN01.2 · Cấp quyền theo vai trò và khu vực

**P0** · Bản v2 · US12 PCN13 TC-08

- **Người dùng và tình huống**
  Quản trị tạo, khóa tài khoản, gán vai trò và phạm vi trực. BGH phân công cán bộ trực ban.
- **Đầu ra**
  Danh sách tài khoản hiện vai trò, khu vực, trạng thái và thời hạn quyền. Giám thị xử lý ca được giao, BGH xem tổng hợp và bằng chứng được cấp, quản trị quản lý thiết bị. Quyền kỹ thuật không tự cấp quyền xem hình.
- **Điều kiện đạt**
  Thử cả thao tác trên giao diện và gọi trực tiếp dịch vụ. Giám thị không thể đổi mô hình, người ngoài khu vực không thể mở clip. Thu hồi quyền phải chặn cả phiên đang mở.

### CN01.3 · Truy vết thao tác

**P0** · Bản v2 · US12 PCN13 TC-08

- **Người dùng và tình huống**
  Mỗi lần xem bằng chứng, tiếp nhận, đổi kết luận, thay quyền, cấu hình hoặc phiên bản đều phát sinh một mục nhật ký.
- **Đầu ra**
  Người kiểm tra được phân quyền tra theo thời gian, tài khoản, hành động, mã tham chiếu và kết quả. Lưu nhật ký chỉ ghi thêm tối thiểu 12 tháng, tách khỏi kho ảnh, ghi chú và nhãn có hạn 30 ngày.
- **Điều kiện đạt**
  Đối chiếu toàn bộ thao tác thử với nhật ký, gồm cả thao tác bị từ chối. Phát hiện được sửa đổi. Nhật ký không chứa ảnh, mật khẩu, token hoặc nội dung ghi chú.

### CN01.4 · Bảo vệ đường truyền và dữ liệu trên ổ đĩa

**P0** · Bản v2 · US12 PCN13 TC-08

- **Người dùng và tình huống**
  Quản trị đưa thiết bị vào mạng trường, cấu hình chứng thư và vùng lưu trữ.
- **Đầu ra**
  Bảng kiểm hiện kết nối TLS 1.3, xác thực hai chiều giữa các thiết bị được quản lý, vùng dữ liệu mã hóa AES-256 và trạng thái chứng thư. Ảnh, clip có chỉ thị không lưu đệm. Camera không công khai ra Internet.
- **Điều kiện đạt**
  Máy không đủ quyền không đọc được dữ liệu trên ổ tháo rời. Kết nối thiết bị sai chứng thư bị từ chối. Khi vùng bảo vệ chưa sẵn sàng, báo lỗi và không ghi bản rõ thay thế.

### CN02.1 · Bắt buộc che mặt ở mọi đầu ra

**P0** · Sửa lỗi · US01 US08 PCN12 TC-07

- **Người dùng và tình huống**
  Giám thị xem trực tiếp hoặc mở một sự kiện. Máy chủ áp dụng che mặt kép cả khi yêu cầu đầu vào muốn tắt chức năng này.
- **Đầu ra**
  Màn hình, ảnh, clip và thông báo chỉ nhận hình đã xử lý. Khi không thể đảm bảo che mặt, che toàn khung hoặc thay bằng “Hình ảnh tạm ẩn”, vẫn báo vị trí và thời gian. Không thu âm.
- **Điều kiện đạt**
  Thử tắt che mặt, thiếu mô hình và lỗi khi đang chạy. Không đầu ra nào trả ảnh gốc. Kiểm thủ công 500 khung có nhiều góc nhìn, ít nhất 95% khuôn mặt che kín. Đếm khuôn mặt thực, kể cả khuôn mặt bộ dò bỏ qua.

### CN03.1 · Kiểm tra điều kiện sử dụng dữ liệu trường

**P0** · Bản v2 · US08 PCN12 PCN14

- **Người dùng và tình huống**
  BGH cùng người phụ trách dữ liệu rà soát mục đích, khu vực, thông báo giám sát, hồ sơ đánh giá tác động và đồng thuận trước khi chạy camera trường.
- **Đầu ra**
  Bảng kiểm nêu từng tài liệu, người phụ trách, ngày duyệt, phạm vi và mục còn thiếu. Tách quyền giám sát khỏi quyền dùng dữ liệu để học lại. Lưu mã tham chiếu đến hồ sơ ở nơi được bảo vệ.
- **Điều kiện đạt**
  Thiếu một mục bắt buộc theo quy trình của trường thì kết quả là “Chưa đủ điều kiện”. Không tự chuyển từ demo sang chạy trường. Có phê duyệt giám sát riêng vẫn chưa đủ để đưa clip vào huấn luyện.

### CN03.2 · Giữ dữ liệu trong mạng trường

**P0** · Quy chuẩn · US03 US08 PCN12 PCN13

- **Người dùng và tình huống**
  Quản trị chọn cấu hình vận hành tại trường và kiểm tra từng nơi nhận thông báo.
- **Đầu ra**
  Danh sách đích được phép chỉ gồm dịch vụ nội bộ. Các kênh đám mây và điểm nhận ngoài phạm vi bị vô hiệu hóa trong cấu hình trường. Nhật ký giao nhận ghi trạng thái từng kênh, không ghi bí mật.
- **Điều kiện đạt**
  Ngắt Internet, giữ mạng nội bộ. Ảnh mờ và cảnh báo vẫn tới máy trực đã cấp quyền. Đích ngoài danh sách bị từ chối và có bản ghi kiểm tra.

### CN19.1 · Xóa đầy đủ dữ liệu hết hạn

**P0** · Sửa lỗi · US08 US18 PCN12

- **Người dùng và tình huống**
  Bộ dọn dữ liệu kiểm tra khi khởi động và định kỳ. Mốc 30 ngày tính từ lúc tạo sự kiện, không đặt lại khi người dùng sửa ghi chú.
- **Đầu ra**
  Sự kiện hết hạn biến mất khỏi tìm kiếm và liên kết cũ. Xóa ảnh, clip, ghi chú, hàng chờ gửi, nhãn phản hồi, tệp tạm và đặc trưng học lại liên quan. Báo cáo ghi số đã xóa, lỗi và lần thử lại.
- **Điều kiện đạt**
  Dùng hai hồ sơ 29 và 31 ngày. Giữ hồ sơ 29 ngày, không còn hồ sơ 31 ngày cả trong feedback_labels.jsonl. Nếu tệp đang bị khóa, chặn truy cập ngay và báo lỗi cho đến khi xóa xong. Giữ riêng nhật ký tối thiểu theo CN01.3.

## 2. Tiếp nhận và xử lý sự việc

Từ lúc xuất hiện cảnh báo đến khi có người nhận, xác minh và đóng hồ sơ.

### CN15.1 · Lập lịch trực và người dự phòng

**P1** · Đề xuất · US03 US04 US12

- **Người dùng và tình huống**
  BGH chọn ngày, giờ, khu vực, người trực chính, người dự phòng và đầu mối trực tổng. Quản trị xác nhận thiết bị nhận thông báo.
- **Đầu ra**
  Lịch trực hiện người đang nhận cảnh báo, người thay thế và các khoảng trống. Khi giao ca, người kế tiếp thấy danh sách sự việc chưa kết thúc và người đang phụ trách.
- **Điều kiện đạt**
  Tạo một ca thiếu người dự phòng, hệ thống báo thiếu. Đổi ca khi còn việc đang mở, không mất phiếu hoặc tạo phiếu thứ hai. Nếu không có người trực phù hợp, báo trực tổng.

### CN15.2 · Gửi nhanh cảnh báo cần xác minh

**P0** · Sửa lỗi · US03 PCN02 TC-02

- **Người dùng và tình huống**
  Khi có nguy cơ mức đỏ, người trực nhận thông báo trên máy tính hoặc điện thoại trong mạng trường, kể cả khi khóa màn hình.
- **Đầu ra**
  Thông báo trung lập có vị trí, giờ và lối mở đúng phiếu. Ba ảnh đã làm mờ, mỗi ảnh dưới 150.000 byte, sẵn sàng trước clip. Người nhận đã xác thực xem được ảnh khi bật bảo vệ. Lưu mốc bắt đầu, gửi và nhận riêng.
- **Điều kiện đạt**
  Đo 100 sự kiện từ khung đầu vượt điều kiện kích hoạt đến lúc điện thoại nhận được thông báo kèm ảnh. Mục tiêu p95 ≤3 giây. Tính cả thời gian hậu kiểm, ghi riêng lần thất bại, không thay giờ nhận bằng giờ máy chủ gửi.

### CN15.3 · Điều tiết hàng chờ màu vàng

**P1** · Quy chuẩn · US03 US04 US06 PCN05

- **Người dùng và tình huống**
  Khi có tình huống chưa đủ rõ, giám thị xem danh sách cần duyệt, sắp theo mức ưu tiên và thời gian.
- **Đầu ra**
  Mỗi ngày hiển thị tối đa 15 ca vàng thông thường, không phát chuông. Báo cáo tách số phát hiện, số đưa vào hàng và số bị giới hạn. Không xóa phiếu đã giao. Sự cố kỹ thuật, ca đỏ và ca té ngã khẩn có luồng riêng.
- **Điều kiện đạt**
  Tạo 16 ca vàng cùng ngày rồi tạo ca khẩn và sự cố camera. Hàng thường có tối đa 15, số bị giới hạn đúng với chênh lệch. Cả hai cảnh báo sau vẫn được xử lý.

### CN16.1 · Nhận xử lý bằng một chạm

**P1** · Bản v2 · US04 US10

- **Người dùng và tình huống**
  Giám thị bấm “Đã nhận” trên phiếu. Hai thiết bị có thể đang xem cùng một ca.
- **Đầu ra**
  Hiển thị “Đã nhận · Chờ kết luận”, người nhận, giờ nhận và thời gian phản hồi. Dừng đồng hồ nhắc nhận, giữ phiếu trong danh sách đang xử lý. Chưa sinh nhãn huấn luyện.
- **Điều kiện đạt**
  Nếu hai người cùng bấm, hệ thống chỉ ghi một người nhận đầu tiên. Người kia thấy người phụ trách. Tải lại trang hoặc khởi động lại vẫn giữ trạng thái. Không cộng vào số ca xác nhận thật.

### CN16.2 · Chuyển cảnh báo đỏ sau 60 giây

**P1** · Bản v2 · US03 US04

- **Người dùng và tình huống**
  Đã phát cảnh báo đỏ nhưng sau 60 giây chưa có người nhận hoặc kết luận.
- **Đầu ra**
  Nhắc người trực chính, chuyển cùng mã phiếu cho dự phòng hoặc trực tổng. Lịch sử hiện giờ chuyển, nơi nhận và kết quả giao. Nếu không gửi được, hiển thị “Chưa giao được” tại bàn trực.
- **Điều kiện đạt**
  Thử nhận ở giây 59 thì không chuyển. Thử để quá 60 giây thì chuyển một lần đến đúng người. Sau khi khởi động lại không tạo thêm phiếu hoặc đặt lại hạn.

### CN16.3 · Kết luận theo đúng loại sự việc

**P1** · Quy chuẩn · US04 US07 US10 US17

- **Người dùng và tình huống**
  Người xử lý xem ảnh, clip và ghi chú rồi chọn xác nhận sự cố, đùa giỡn, báo nhầm hoặc “Không chắc”. Với té ngã, dùng “Xác nhận té ngã”.
- **Đầu ra**
  Kết quả rõ ràng chuyển sang lịch sử với loại, người xác minh, giờ và ghi chú. “Không chắc” chuyển người duyệt tiếp và vẫn còn mở. Tách loại sự việc khỏi kết luận, không biến té ngã hoặc lỗi camera thành nhãn bạo lực.
- **Điều kiện đạt**
  Thử từng lựa chọn và mở lại trên máy khác. Các bộ đếm đổi đúng một lần. “Không chắc”, “Đã nhận”, ca kỹ thuật và ca chưa duyệt không tạo nhãn học lại. Thay đổi trạng thái mới phải được duyệt trong hợp đồng API.

### CN16.4 · Nhắc duyệt sau 24 giờ và tổng hợp sau 7 ngày

**P1** · Quy chuẩn · US04 US10

- **Người dùng và tình huống**
  Ca vàng vẫn chưa có kết luận sau 24 giờ từ lúc vào hàng chờ của người trực.
- **Đầu ra**
  Đánh dấu “Quá hạn”, chuyển cho người dự phòng và hiển thị thời gian tồn. Từ 7 ngày chưa duyệt, BGH nhận số lượng theo khu vực, không kèm hình hoặc ghi chú cá nhân.
- **Điều kiện đạt**
  Giả lập trước và sau từng mốc. Nhận xử lý không đặt lại hạn duyệt. Ca đã kết luận biến mất khỏi danh sách tồn. Không gửi trùng báo cáo trong cùng kỳ.

### CN16.5 · Báo sự việc hệ thống bỏ sót

**P1** · Bản v2 · US04 US10 US11

- **Người dùng và tình huống**
  Giáo viên bấm “Báo bỏ sót”, chọn giờ ước tính, khu vực, loại sự việc và mô tả ngắn. Có thể liên kết phiếu gần thời điểm đó.
- **Đầu ra**
  Sinh mã báo cáo, nguồn “Giáo viên báo”, người gửi, thời điểm và trạng thái chờ đối chiếu. Nếu không có bằng chứng, ghi rõ “Không có clip”. Người duyệt xác định bỏ sót thật, trùng hoặc chưa đủ căn cứ.
- **Điều kiện đạt**
  Báo một ca không có video vẫn lưu được. Ghép hai báo cáo cùng sự việc chỉ tính một ca bỏ sót đã xác minh. Không tự tạo điểm AI hay nhãn huấn luyện. Báo cáo BGH tách ca giáo viên báo khỏi ca máy phát hiện.

### CN16.6 · Duyệt độc lập và sửa kết luận

**P1** · Quy chuẩn · US04 US10 US12 PCN13

- **Người dùng và tình huống**
  Người xử lý khai báo có liên quan đến sự việc, hoặc đề nghị sửa một kết luận đã lưu.
- **Đầu ra**
  Chuyển hồ sơ đến người có quyền duyệt độc lập. Lưu kết quả cũ, kết quả mới, người đề nghị, người duyệt, thời điểm và lý do. Chỉ phiên bản được duyệt mới ảnh hưởng thống kê và nhãn.
- **Điều kiện đạt**
  Người liên quan không thể tự hoàn tất một mình. Khi sửa kết luận, tổng số sự việc không tăng, các nhóm kết quả thay đổi đúng và nhãn cũ bị loại khỏi đợt học kế tiếp.

### CN18.1 · Tạo clip đủ ngữ cảnh trước và sau

**P1** · Sửa lỗi · US05 PCN03 TC-02

- **Người dùng và tình huống**
  Sau khi cảnh báo, bộ ghi lưu các khung trước thời điểm kích hoạt và tiếp tục lấy thêm khung sau đó, trong khi giám thị đã xem được ảnh.
- **Đầu ra**
  Phiếu hiện “Đang tạo”, “Sẵn sàng”, “Thiếu đoạn” hoặc “Không tạo được”, thời lượng thực và lý do nếu thiếu. Clip đầy đủ kéo dài 6 giây, không âm thanh, đã che mặt, cùng mã với ba ảnh.
- **Điều kiện đạt**
  Nguồn liên tục phải phát được clip 6 giây trong ≤15 giây, không làm giảm tốc độ giám sát. Thử sự cố ở khung đầu và lúc nguồn ngắt. Không đánh dấu đủ khi chỉ có 1 khung, không lặp ảnh để giả đủ thời lượng.

### CN19.2 · Lưu khi mất kết nối và gửi bù

**P1** · Bản v2 · US03 US18 PCN13 TC-04

- **Người dùng và tình huống**
  Đường đến thiết bị nhận bị gián đoạn trong khi camera vẫn hoạt động. Máy biên lưu sự kiện và trạng thái gửi theo từng người nhận.
- **Đầu ra**
  Màn hình hiện số chờ gửi, lần thử cuối và tình trạng kết nối. Có mạng lại, gửi theo thứ tự phát sinh, giữ giờ gốc, gắn “Gửi bù” và tránh báo lại như ca mới với phiếu đã xử lý.
- **Điều kiện đạt**
  Ngắt đường gửi 24 giờ, khởi động lại giữa chừng và nối lại. Đối chiếu 100% sự kiện đã tạo được lưu, ít nhất 99% thông báo cần gửi được giao, không trùng mã tại bên nhận. Tách lỗi mất camera khỏi mất kênh nhận.

## 3. Tra cứu và báo cáo

Giám thị tìm từng sự việc. Ban giám hiệu theo dõi số liệu và các trường hợp còn tồn.

### CN14.1 · Hiển thị đúng trạng thái giám sát

**P1** · Bản v2 · US01 US06 PCN11

- **Người dùng và tình huống**
  Giáo viên mở màn hình trên điện thoại hoặc máy trực, bật chuông, chuyển ứng dụng rồi quay lại.
- **Đầu ra**
  Thấy vị trí, hình đã mờ, thời điểm nhận hình gần nhất và một trạng thái rõ ràng như “Đang giám sát”, “Đang nối lại”, “Đã mất tín hiệu” hoặc “Chạy thử im lặng”. Trình duyệt từ chối thông báo thì hiện hướng dẫn và trạng thái chuông thực.
- **Điều kiện đạt**
  Cắt luồng khi vẫn còn ảnh cũ, không để giáo viên hiểu đó là hình trực tiếp. Khi nối lại không cần tải lại trang, không phát lại chuông cũ. Kiểm tra cả bản cài trên điện thoại, dùng tiếng Việt và không hiện thuật ngữ kỹ thuật.

### CN20.1 · Tra cứu trọn 30 ngày

**P1** · Bản v2 · US05 US10 PCN11

- **Người dùng và tình huống**
  Giám thị chọn khoảng ngày, mức cảnh báo, loại sự việc và tình trạng xử lý. Máy chủ lọc toàn bộ dữ liệu được phép xem rồi mới chia trang.
- **Đầu ra**
  Kết quả có tổng số khớp, số trang hoặc nút xem tiếp, thời gian, khu vực, trạng thái và người phụ trách. Khi mở phiếu rồi quay lại, giữ nguyên bộ lọc. Phân biệt “Không có kết quả” với lỗi tải.
- **Điều kiện đạt**
  Tạo trên 200 phiếu, tìm đúng phiếu thứ 201 còn chờ. Tổng phải bằng số khớp mọi trang. Không trùng hoặc bỏ phiếu khi đang xem mà có sự kiện mới. Kiểm tra ranh giới ngày theo giờ trường.

### CN20.2 · Xem diễn biến một sự việc

**P1** · Đề xuất · US04 US05 US10

- **Người dùng và tình huống**
  Người có quyền mở một phiếu từ thông báo, lịch sử hoặc báo cáo.
- **Đầu ra**
  Một dòng thời gian thể hiện lúc bắt đầu, phát hiện, gửi, nhận, chuyển dự phòng, mở clip, quyết định và các lần sửa. Kèm ảnh mờ, trạng thái clip, ghi chú và nguồn phát hiện. Mốc chưa ghi nhận được để trống có giải thích.
- **Điều kiện đạt**
  Mở lại sau khi đổi ca, thứ tự và người thao tác khớp nhật ký. Không suy ra giờ nhận từ giờ gửi. Khi quyền bị thu hồi, liên kết không còn mở được bằng chứng.

### CN20.3 · Bảng tổng hợp cho ban giám hiệu

**P1** · Đề xuất · US10 US11 PCN05

- **Người dùng và tình huống**
  BGH chọn ngày, tuần hoặc tháng trong thời gian còn dữ liệu và chọn khu vực được phép.
- **Đầu ra**
  Bảng đếm riêng số đỏ, vàng, chờ nhận, chờ kết luận, quá hạn, xác nhận thật, đùa giỡn, báo nhầm và bỏ sót đã xác minh. Hiện tỉ lệ nhận trong 60 giây, thời gian phản hồi và số giờ có dữ liệu. Bấm một chỉ số để xem danh sách tương ứng theo quyền.
- **Điều kiện đạt**
  Tỉ lệ nhận đúng hạn bằng số ca đỏ nhận trong 60 giây chia số ca đỏ đã đến hạn hoặc đã nhận, mỗi ca tính một lần. Hiện tử số và mẫu số. Chưa có ca đủ điều kiện thì hiện “Chưa có dữ liệu”. Ghi rõ phần kỳ bị thiếu do giới hạn 30 ngày.

### CN20.4 · Báo cáo cuối ngày không kèm hình

**P1** · Quy chuẩn · US10 US14 PCN05

- **Người dùng và tình huống**
  Đến giờ chốt theo giờ trường, hệ thống tổng hợp dữ liệu ngày và gửi cho người được phân quyền.
- **Đầu ra**
  BGH nhận số cảnh báo, kết quả xác minh, ca còn tồn, số vàng bị giới hạn, ca bỏ sót và thời gian mất giám sát. Phần kỹ thuật có thời gian mất điện, nhiệt độ và phiên bản đang chạy. Báo rõ khoảng không đo được.
- **Điều kiện đạt**
  Tổng theo ngày phải khớp danh sách khi dùng cùng bộ lọc. Báo cáo không chứa ảnh, liên kết media, tên học sinh hay ghi chú. Gửi bù sau mất mạng không tạo thêm bản cùng kỳ.

## 4. Camera và thiết bị

Nhận biết khi giám sát bị gián đoạn, báo đúng người và kiểm tra khả năng tự phục hồi.

### CN04.1 · Giữ ổn định một nguồn hình và tách dữ liệu thử

**P1** · Bản v2 · US02 US09 PCN01 PCN10 TC-01

- **Người dùng và tình huống**
  Người được phép chọn camera trường, webcam hoặc video thử. Quản trị kiểm tra kết nối camera và đầu ghi.
- **Đầu ra**
  Hiển thị tên nguồn, trạng thái và cảnh báo khi chuyển sang thử nghiệm. Đề xuất gắn nhãn “Dữ liệu thử” để không gửi ra ca trực hay cộng vào số liệu trường. Ẩn thông tin đăng nhập camera.
- **Điều kiện đạt**
  Thử nguồn hợp lệ, nguồn lỗi, video mẫu và chuyển lại camera. Nhiều người cùng xem vẫn chỉ có một kết nối gốc qua MediaMTX. Trên Jetson kiểm tra NVDEC và chuyển 1 FPS khi vắng sang 12 FPS khi hoạt động.

### CN05.1 · Vẽ vùng loại trừ trên ảnh đã che mặt

**P2** · Bản v2 · US13

- **Người dùng và tình huống**
  Quản trị chọn các điểm quanh gương hoặc khu vực ngoài cổng, xem trước, sửa và lưu đa giác.
- **Đầu ra**
  Lớp phủ hiển thị vùng bỏ qua, tên camera, người sửa, thời gian và phiên bản. Có thể khôi phục cấu hình trước. Nêu rõ vùng loại trừ chỉ tác động phát hiện, không vô hiệu hóa che mặt.
- **Điều kiện đạt**
  Từ chối đa giác dưới ba điểm, tự cắt hoặc vượt khung. Khởi động lại vẫn thấy đúng vùng. Người chỉ ở trong vùng bỏ qua không sinh cảnh báo, tình huống bên ngoài vẫn được xử lý.

### CN05.2 · Áp dụng hiệu chuẩn theo vị trí lắp

**P1** · Sửa lỗi · US13 PCN04 TC-10

- **Người dùng và tình huống**
  Quản trị chọn mặt sàn phẳng hoặc cầu thang, nhập các mốc tham chiếu và chạy thử trước khi áp dụng.
- **Đầu ra**
  Khu vực phẳng dùng ma trận phối cảnh nếu đủ mốc. Cầu thang hoặc lớp đông dùng tỉ lệ thân người. Hiện phương pháp đang áp dụng, kết quả kiểm tra và lý do nếu không thể nạp.
- **Điều kiện đạt**
  Dùng cùng cảnh thử với hai cấu hình để xác nhận bộ theo dõi thực sự dùng tham số đã chọn. Nếu mốc không hợp lệ, báo lỗi, giữ phiên bản hợp lệ trước. Kiểm tra lại khi camera bị xoay.

### CN06.1 · Cảnh báo khi thiết bị ngừng phản hồi

**P1** · Quy chuẩn · US06 US14 PCN07 PCN08 TC-06

- **Người dùng và tình huống**
  Máy biên gửi tín hiệu mỗi 30 giây cho bộ theo dõi độc lập trong mạng trường. Quản trị mở trang sức khỏe thiết bị.
- **Đầu ra**
  Hiển thị thời điểm liên lạc cuối, camera, bộ nhớ, dung lượng đĩa, nhiệt độ, nguồn dự phòng và thời gian hoạt động. Thiếu chỉ số ghi “Chưa đo”. Nếu mất liên lạc 2 phút, nơi theo dõi độc lập báo quản trị.
- **Điều kiện đạt**
  Tắt hẳn thiết bị, bên nhận còn hoạt động phải báo mất liên lạc trong 2 phút. Khi thiết bị trở lại, đóng đúng sự cố và ghi thời gian gián đoạn. Không phụ thuộc máy đã tắt để tự gửi cảnh báo.

### CN06.2 · Ghi giờ và độ lệch đồng hồ thực tế

**P1** · Sửa lỗi · US10 US18 PCN09

- **Người dùng và tình huống**
  Thiết bị kiểm tra đồng hồ phần cứng và đồng bộ mạng khi khởi động, sau mất điện và trong lúc chạy.
- **Đầu ra**
  Lưu thời gian chuẩn của từng sự kiện và độ lệch đo được. Màn hình hiển thị giờ trường. Nếu không đo được, ghi “Chưa đồng bộ”, không điền 0 hoặc khẳng định thời gian chính xác.
- **Điều kiện đạt**
  Khi đồng bộ, độ lệch tuyệt đối ≤100 ms. Ngắt đồng bộ, thử khởi động lại và kiểm tra thứ tự sự kiện. Các phép đo trễ dùng hai đồng hồ chưa tin cậy phải được gắn cờ.

### CN07.1 · Tách mất camera khỏi hàng chờ xác minh

**P0** · Sửa lỗi · US06 PCN08 TC-06

- **Người dùng và tình huống**
  Luồng hình mất trong khi máy biên còn hoạt động. Hệ thống thử nối lại và báo riêng bộ phận kỹ thuật.
- **Đầu ra**
  Giám thị thấy “Mất tín hiệu” và giờ hình cuối. Kỹ thuật nhận mã sự cố, vị trí, giờ mất và giờ phục hồi. Đề xuất báo mất luồng trong 30 giây và cập nhật cùng phiếu nếu kéo dài 60 giây.
- **Điều kiện đạt**
  Sau khi đủ 15 ca vàng, ngắt camera 65 giây vẫn có đúng một phiếu kỹ thuật. Không trừ hạn mức nghiệp vụ hoặc làm chậm ca đỏ. Tự nối trong ≤5 giây kể từ khi nguồn có thể truy cập lại.

### CN07.2 · Phát hiện camera bị che hoặc lệch góc

**P1** · Bản v2 · US06 US13 PCN08 TC-06

- **Người dùng và tình huống**
  Luồng vẫn truyền nhưng hình đen, bị che, đứng hình hoặc góc nhìn đổi đáng kể so với mốc đã duyệt.
- **Đầu ra**
  Tạo cảnh báo “Cần kiểm tra camera” kèm loại bất thường, vị trí, thời điểm và trạng thái khắc phục. Nếu góc nhìn thay đổi, đánh dấu cần kiểm tra lại vùng loại trừ và hiệu chuẩn.
- **Điều kiện đạt**
  Che ống kính, thử xoay 15–30° và đổi ánh sáng bình thường. Mục tiêu báo bất thường thực trong ≤60 giây. Không tự dùng góc nhìn mới làm mốc chuẩn khi chưa được xác nhận.

### CN23.1 · Tự khôi phục khi phần mềm treo

**P1** · Bản v2 · US18 PCN08 TC-05

- **Người dùng và tình huống**
  Bộ giám sát kiểm tra tiến độ đọc và xử lý khung hình, kể cả lúc tiến trình còn tồn tại nhưng không làm việc.
- **Đầu ra**
  Tự khởi động lại dịch vụ, nối lại camera và hàng chờ. Nhật ký ghi nguyên nhân, lúc phát hiện, thời gian phục hồi, kết quả và số phiếu đang chờ. Nếu liên tục thất bại phải báo kỹ thuật.
- **Điều kiện đạt**
  Thử dừng tiến trình và giả lập treo riêng biệt. Với nguồn sẵn sàng, hình mới được xử lý trong ≤60 giây, không chỉ kiểm tra cổng web. Không mất phiếu đã ghi và không gửi trùng.

## 5. Nhận diện tình huống

Phân biệt xô xát, dồn góc, đùa giỡn và té ngã. Kết luận cuối cùng thuộc về người xác minh.

### CN09.1 · Theo dõi nhiều tương tác trong cùng khung hình

**P1** · Sửa lỗi · US15 PCN01 PCN04 TC-10

- **Người dùng và tình huống**
  Ở hành lang đông, nhiều cặp cùng tiến lại gần nhau. Bộ theo dõi xếp hạng tối đa 12 cặp và cấp lượt phân tích theo nguy cơ, độ mới và thời gian chờ.
- **Đầu ra**
  Mỗi cặp có mã tạm, cửa sổ quan sát và điểm riêng. Nhật ký thử nghiệm cho biết cặp nào đã được đánh giá, bị trì hoãn hoặc mất dấu. Giữ giới hạn một tác vụ video nặng cùng lúc.
- **Điều kiện đạt**
  Dựng ca có hai tương tác đồng thời, cặp đứng thứ hai mới có nguy cơ. Cả hai được đánh giá nếu còn hiện diện, không tráo kết quả khi thứ hạng đổi. Báo số lần đổi mã, cặp bỏ qua và độ trễ trên thiết bị đích.

### CN10.1 · Dùng cùng công thức tính điểm khi đo và khi chạy

**P0** · Sửa lỗi · US15 PCN04 PCN06 TC-09

- **Người dùng và tình huống**
  Kỹ sư đưa cùng đầu ra hai nhánh, mức che khuất, nhiệt độ và cấu hình ngưỡng vào bộ kiểm định và phần mềm camera.
- **Đầu ra**
  Hai bên dùng chung phép kết hợp logit rồi chuyển sang xác suất. Báo cáo đối chiếu từng mẫu có điểm hai nhánh, điểm hợp nhất, chênh lệch và quyết định trước và sau khi kiểm tra chuyển động. Gắn cờ khi thiếu nhánh hoặc điểm quá cũ.
- **Điều kiện đạt**
  Với xác suất 0,10 và 0,95, che khuất 0, cấu hình hiện tại phải cùng cho xấp xỉ 0,8956 trước hậu kiểm. Thử sát ngưỡng 0,86, hai bên không đổi phía. Kiểm tra trên tập phát triển, không chỉnh theo tập khóa.

### CN10.2 · Nhận biết tình huống dồn góc riêng với xô xát

**P1** · Bản v2 · US15 PCN04 PCN05 TC-10

- **Người dùng và tình huống**
  Có dấu hiệu áp sát kéo dài ở biên hoặc nhiều người vây quanh một người. Đánh giá chuyển động và hình ảnh qua nhiều khung.
- **Đầu ra**
  Tách loại “Có dấu hiệu dồn góc” khỏi “Có dấu hiệu xô xát”. Phiếu nêu vị trí, thời gian, ảnh và clip mờ mặt, dùng lời mời xác minh. Không quy kết hành vi hay danh tính.
- **Điều kiện đạt**
  Đối chiếu các ca ép biên kéo dài từ 3 giây, bị vây, xếp hàng và tụ tập bình thường. Bộ thử phải tạo được đúng loại bullying_corner, báo riêng số phát hiện và báo nhầm. Ghi thời gian từ dấu hiệu đầu và từ khi đủ điều kiện kích hoạt.

### CN11.1 · Hạn chế báo nhầm khi đùa giỡn

**P1** · Bản v2 · US15 PCN05 TC-09

- **Người dùng và tình huống**
  Sau va chạm, hệ thống quan sát thêm 1,5 giây để xem hai người có cùng đi, đổi vai hay tiếp tục có dấu hiệu nguy hiểm.
- **Đầu ra**
  Ca đủ dấu hiệu đùa giỡn được bỏ qua, không phát chuông hoặc lưu clip nghiệp vụ. Ca chưa rõ chuyển hàng vàng. Ca nguy cơ cao tiếp tục được xử lý. Báo cáo thử nghiệm nêu lý do giữ hoặc loại.
- **Điều kiện đạt**
  Kiểm tra quyết định cuối sau đủ 1,5 giây, gồm đi cùng hướng, va chạm nghiêm trọng và mất dấu. Mục tiêu lọc đúng ≥88% ca đùa giỡn trong bộ có nhãn, báo riêng ca thật bị loại sai.

### CN12.1 · Phân biệt ngã đột ngột với ngồi hoặc cúi

**P1** · Bản v2 · US02 US07 PCN04 PCN05 TC-10

- **Người dùng và tình huống**
  Khi bật theo dõi té ngã, hệ thống quan sát biến đổi tư thế theo thời gian, tốc độ hạ thấp và trạng thái sau đó. Không cần có người thứ hai.
- **Đầu ra**
  Giám thị nhận “Có dấu hiệu té ngã, cần kiểm tra hỗ trợ”, vị trí, giờ và bằng chứng đã che mặt. Có nút xác nhận té ngã hoặc báo nhầm. Khi tắt kênh này, nhận diện xô xát vẫn hoạt động.
- **Điều kiện đạt**
  Báo cáo riêng 79 clip ngã và 75 clip sinh hoạt dùng để hiệu chuẩn. Thử thêm ngồi buộc dây giày, cúi, nằm sẵn và ngã thật có nhãn. Ghi số đúng, sai, bỏ sót và độ trễ trên nhóm độc lập. Chốt ngưỡng đạt riêng trước khi nghiệm thu.

## 6. Huấn luyện và phát hành

Kiểm soát dữ liệu, đo chất lượng, thay mô hình và quay về phiên bản an toàn.

### CN21.1 · Hiển thị đúng khả năng huấn luyện của từng máy

**P1** · Bản v2 · US16 PCN11

- **Người dùng và tình huống**
  Kỹ sư mở trang huấn luyện trên máy phát triển hoặc kiểm tra trạng thái gói vận hành trên Jetson.
- **Đầu ra**
  Máy phát triển hiện 6 nguồn dữ liệu, số clip theo tập, bước đang chạy, tiến độ, nhật ký, lỗi và tệp kết quả. Nguồn thiếu quyền tải hiển thị rõ. Trên máy chỉ có gói vận hành, ẩn hoặc vô hiệu hóa nút không thể chạy.
- **Điều kiện đạt**
  Thử thiếu dữ liệu, dừng tác vụ, chạy lỗi và chưa có báo cáo đo. Không hiển thị số giả hoặc báo hoàn tất sai. Máy Jetson không cần cài bộ huấn luyện để sử dụng camera.

### CN21.2 · Kích hoạt đúng mô hình đã chọn

**P1** · Sửa lỗi · US16 PCN06

- **Người dùng và tình huống**
  Kỹ sư chọn phiên bản để thử trên máy phát triển. Dịch vụ nạp đúng gói vào phiên thử và chạy một mẫu kiểm tra trước khi chuyển.
- **Đầu ra**
  Hiển thị phiên bản yêu cầu, phiên bản thực chạy, chế độ suy luận, kết quả nạp thử và lỗi nếu có. Mã trả về, màn hình và trạng thái hệ thống thống nhất.
- **Điều kiện đạt**
  Khi yêu cầu motion_fallback trên máy thử, chỉ được báo thành công nếu chế độ thực đã đổi tương ứng. Tệp hỏng phải báo thất bại, giữ bản cũ. Không cho tắt nhánh video trong vận hành Config A.

### CN22.1 · Kiểm định dữ liệu ngoài môi trường huấn luyện

**P1** · Bản v2 · US15 US17 PCN04 PCN06 TC-09

- **Người dùng và tình huống**
  Kỹ sư bổ sung dữ liệu có quyền sử dụng từ bối cảnh khác, gồm ca thật và mẫu dễ nhầm. Tách theo nguồn, người tham gia và vị trí ghi hình.
- **Đầu ra**
  Bảng số mẫu dương, âm theo nguồn và nhóm, báo cáo trùng lặp, danh sách tập khóa cùng mã kiểm tra. Tách riêng kết quả trong miền và ngoài miền. Khi thiếu lớp âm, FPR và ROC-AUC hiện “Không đủ dữ liệu”. Mốc đề xuất cho bộ nghiệm thu sản phẩm theo tài liệu 03 là ≥100 ca xô xát hoặc bắt nạt, ≥100 ca ngã, ≥300 mẫu âm khó và 8–10 giờ video liên tục.
- **Điều kiện đạt**
  Không trùng nguồn giữa các tập theo quy trình kiểm toán. Tập ngoài miền hiện chỉ có 5 ca dương phải được cảnh báo thiếu mẫu. Khớp ngưỡng trên val, không dùng lại tập khóa cũ để tối ưu. Chốt trước tập độc lập cho vòng đánh giá mới.

### CN22.2 · Chọn phản hồi hợp lệ để học lại

**P2** · Quy chuẩn · US17 PCN12 PCN14

- **Người dùng và tình huống**
  Người quản lý duyệt danh sách phản hồi đã xác minh và có quyền dùng cho huấn luyện. Kỹ sư phối hợp với tập mẫu cố định để hạn chế lệch dữ liệu.
- **Đầu ra**
  Danh sách có mã mẫu, kết luận, nguồn, hạn dùng, phiên bản nhãn, quyết định đưa vào hoặc loại và lý do. Các ca thiếu đồng thuận, chưa chắc, chỉ tiếp nhận, bị trùng hoặc hết hạn phải bị loại.
- **Điều kiện đạt**
  Đối chiếu từng nhóm mẫu thử, không lọt mẫu bị cấm. Khi sửa nhãn hoặc thu hồi quyền, đợt kế tiếp không còn dùng bản cũ. Báo được số lượng trước và sau lọc.

### CN22.3 · Duyệt bản học lại và khôi phục bản trước

**P2** · Quy chuẩn · US17 PCN04 PCN05 TC-09

- **Người dùng và tình huống**
  Kỹ sư so sánh bản mới với bản đang chạy trên bộ kiểm định cố định. Bản đủ điều kiện được đánh giá im lặng 7 ngày trước khi quản trị duyệt.
- **Đầu ra**
  Bảng so sánh độ bao phủ ca thật, báo nhầm, độ trễ và tài nguyên, không kèm hình. Ghi quyết định, người duyệt, thời điểm và phiên bản. Giữ hai gói trước đã xác thực để khôi phục có kiểm soát.
- **Điều kiện đạt**
  Chặn nếu recall giảm hơn 1 điểm phần trăm hoặc tỉ lệ báo nhầm tăng. Bản thử không gửi cảnh báo tới giáo viên. Thử khôi phục cả mô hình và cấu hình ngưỡng. Khi đổi kiến trúc chính, quản lý kèm bộ kiểm định và tập neo mới.

### CN08.1 · Xác nhận khả năng hoạt động thực trên Jetson

**P1** · Sửa lỗi · US14 US15 PCN01 PCN07 TC-12

- **Người dùng và tình huống**
  Quản trị cài gói vận hành, kiểm tra chữ ký, mã kiểm tra toàn vẹn và chạy thử từng thành phần trên bo mạch.
- **Đầu ra**
  Biên bản tách rõ “Có tệp”, “Nạp được”, “Suy luận được” và “Đang dùng tăng tốc” cho từng mô hình. Ghi phiên bản, thiết bị thực dùng, tốc độ, bộ nhớ, nhiệt độ và lý do chuyển chế độ.
- **Điều kiện đạt**
  Bỏ thiếu một tệp trong bộ thử hoặc chuyển một phiên sang CPU phải làm báo cáo phản ánh đúng. Chỉ xác nhận mục tiêu 4/4 TensorRT FP16 sau khi từng thành phần thực chạy trên Jetson. Không suy ra từ danh sách bộ tăng tốc có sẵn.

### CN08.2 · Kiểm soát gói cập nhật

**P1** · Quy chuẩn · US12 US14 PCN13 TC-08

- **Người dùng và tình huống**
  Quản trị chọn gói phần mềm hoặc mô hình để phát hành. Thiết bị xác thực gói và kiểm tra quyền cập nhật.
- **Đầu ra**
  Phiếu phát hành có phiên bản, chữ ký, danh mục thành phần phần mềm, kết quả rà soát, người duyệt và trạng thái cài. Lỗi cập nhật phải giữ bản còn dùng được và báo lý do.
- **Điều kiện đạt**
  Từ chối gói sai chữ ký, gói không tương thích hoặc yêu cầu hạ cấp trái phép. Quy trình phát hành trong tài liệu dự án chặn thành phần có lỗi CVSS từ 7 chưa xử lý. Kiểm tra riêng đường khôi phục bản đã duyệt.

### CN21.3 · Đồng bộ hợp đồng dữ liệu giữa giao diện và máy chủ

**P1** · Đề xuất · US04 US05 US12 US16 PCN11

- **Người dùng và tình huống**
  Nhóm phát triển đối chiếu danh sách API, kiểu dữ liệu và các trạng thái mới trước khi lập trình từng phần.
- **Đầu ra**
  Bản đối chiếu 21 REST và 1 WebSocket hiện có với tài liệu 15 REST và 1 WebSocket. Sáu thao tác cần bổ sung mô tả gồm tải video lên, tổng hợp sự kiện, liệt kê và dừng tác vụ, trạng thái và gửi thử thông báo.
- **Điều kiện đạt**
  Mỗi thao tác có vai trò được phép, đầu vào, đầu ra, lỗi và bài kiểm tra. Kiểu dữ liệu giao diện khớp máy chủ theo snake_case. Các trạng thái mới như “Không chắc” và “Thiếu đoạn” phải có phương án tương thích trước khi dùng.

## CN22. Tự học theo môi trường

CN22 và US17. Chỉ dùng 1 camera. Giữ nguyên dữ liệu, mô hình và ngưỡng hiện tại khi bắt đầu. Không cần thu mẫu hoặc huấn luyện trước.

**Đặc tả đề xuất. Camera vẫn giám sát trong lúc thu mẫu. Phản hồi chỉ ảnh hưởng đến cảnh báo sau khi bản mới được kiểm định và phê duyệt.**

Ví dụ tại hành lang. Máy báo xô xát khi học sinh xếp hàng. Giám thị chọn “Báo nhầm”. Clip đủ điều kiện trở thành ví dụ xếp hàng dễ gây nhầm. Ở lần khác, có người ngã ngay trong hàng. Giám thị chọn “Xác nhận té ngã”. Khi kiểm tra bản mới, cần thử lại cả hai tình huống trên các clip độc lập.

### I. Khởi động với một camera và học dần từ hình ảnh thực tế

#### TH01. Dùng ngay cấu hình hiện tại

- **Tình huống**
  Người vận hành kết nối một camera như hiện nay. Lần đầu sử dụng không cần tải ảnh mẫu, gắn nhãn, tạo hồ sơ thủ công hoặc huấn luyện lại.
- **Đầu ra**
  Hệ thống dùng nguyên mô hình, ngưỡng và chế độ cảnh báo hiện tại. Dữ liệu gốc và các tập đã chia được giữ nguyên. Kho mẫu bổ sung của camera ban đầu có 0 mẫu.
- **Điều kiện đạt**
  So sánh cùng đoạn video thử trước và sau khi bật thu mẫu. Khi chưa phê duyệt bản mới, kết quả cảnh báo phải tương đương bản đang dùng. Vẫn giám sát được khi chưa có mẫu mới.

#### TH02. Học bối cảnh trong lúc giám sát

- **Tình huống**
  Khi được phép, hệ thống tự lấy mẫu hình ảnh đã che mặt từ chính camera đang chạy. Người duyệt có thể đánh dấu thêm khoảng thời gian bình thường. Loại ảnh lỗi, lặp và hình thử nghiệm.
- **Đầu ra**
  Tự tạo hồ sơ cho góc nhìn hiện tại, ghi độ sáng, bố cục và mật độ người theo giờ. Hiện số mẫu chờ duyệt, được dùng và bị loại. Không nhận dạng từng người.
- **Điều kiện đạt**
  Ảnh tĩnh chỉ dùng để học bối cảnh. Không dùng một ảnh để kết luận một chuyển động là vô hại hoặc để huấn luyện hành vi theo thời gian.

#### TH03. Học nhịp sinh hoạt

- **Tình huống**
  Khi có quyền thu mẫu, hệ thống lấy các đoạn ngắn ở cùng camera vào lúc vắng, đổi tiết và giờ ra chơi. Người duyệt xem trước và xác nhận theo lô.
- **Đầu ra**
  Bản đồ theo vùng và giờ cho biết mật độ, hướng đi, mức chuyển động thường gặp và phần còn thiếu. Tách mẫu tự thu chưa duyệt khỏi mẫu đã xác nhận.
- **Điều kiện đạt**
  Đoạn không có cảnh báo chỉ là mẫu đề xuất. Bỏ qua khoảng mất hình, bị che hoặc trùng thời gian có sự cố. Báo bỏ sót về sau phải loại mẫu bình thường liên quan.

#### TH04. Dùng thông tin đã học

- **Tình huống**
  Hệ thống thử phân biệt các hoạt động cùng vùng, cùng khung giờ trên một camera. Khi chưa đủ mẫu, camera vẫn dùng khả năng nhận diện ban đầu.
- **Đầu ra**
  Hoạt động khác thường có thể được đưa vào danh sách cần xem. Mô hình phát hiện xô xát và té ngã vẫn chạy. Bất thường đơn thuần không đủ để kết luận có bạo lực.
- **Điều kiện đạt**
  Cùng một hành lang đông người, thử cả đi ngang bình thường và có người ngã. Tần suất đông người không được làm mất cảnh báo té ngã hoặc chặn một cảnh báo đỏ.

#### TH05. Khi đổi vị trí camera

- **Tình huống**
  Khi camera xoay, chuyển chỗ hoặc cảnh thay đổi kéo dài, hệ thống tạm ngừng cập nhật hồ sơ và đề nghị quản trị kiểm tra.
- **Đầu ra**
  Nếu đổi vị trí, dùng lại bản mặc định và thu riêng mẫu cho góc mới. Chỉ một góc nhìn hoạt động tại một thời điểm. Không áp dụng các điều chỉnh của góc cũ.
- **Điều kiện đạt**
  Nếu bị che hoặc mất tín hiệu, báo kỹ thuật và không học hình lỗi. Thay đổi ánh sáng ngắn hạn không tự xóa hồ sơ cũ. Trở lại vị trí cũ phải xác nhận đúng góc.

### II. Giáo viên xác minh và tạo mẫu học

#### TH06. Báo nhầm

- **Tình huống**
  Giám thị mở ảnh và clip rồi bấm “Báo nhầm”. Có thể chọn nguyên nhân như xếp hàng, chạy chơi hoặc cúi nhặt đồ.
- **Đầu ra**
  Phiếu ghi kết luận và lý do. Đoạn hợp lệ được đề xuất làm mẫu dễ gây nhầm cho đúng loại cảnh báo, kèm mã môi trường. Hiện “Đã lưu phản hồi”.
- **Điều kiện đạt**
  Bấm lại không sinh mẫu thứ hai. Một lần báo nhầm không đổi ngưỡng, không tắt cảnh báo của khu vực và không biến mọi hành vi tương tự thành bình thường.

#### TH07. Đùa giỡn

- **Tình huống**
  Giám thị chọn “Đùa giỡn” khi hình ảnh cho thấy vui chơi, không có sự cố. Nếu chưa chắc, chuyển duyệt tiếp.
- **Đầu ra**
  Giữ nhãn đùa giỡn riêng để kiểm tra khả năng phân biệt với xô xát. Chỉ dùng làm mẫu âm cho bài toán phù hợp sau khi duyệt.
- **Điều kiện đạt**
  Chơi đuổi bắt không tự thành mẫu âm cho té ngã. Nếu phát hiện một người ngã trong lúc chơi, ghi nhận riêng sự cố đó.

#### TH08. Xác nhận sự cố

- **Tình huống**
  Giám thị chọn “Xác nhận sự cố”, chọn đúng loại xô xát, dồn góc hoặc té ngã, kiểm tra thời điểm và lưu.
- **Đầu ra**
  Phiếu lưu loại thật, kết quả máy dự đoán ban đầu, ảnh và tham chiếu clip đã che mặt. Nếu đủ điều kiện, tạo một mẫu dương chờ duyệt huấn luyện.
- **Điều kiện đạt**
  Máy báo xô xát nhưng người dùng xác nhận té ngã thì nhãn thật là té ngã. Nếu clip chưa hoàn tất, trạng thái là “Chờ clip”, không báo đã đưa vào huấn luyện.

#### TH09. Báo bỏ sót

- **Tình huống**
  Giáo viên ghi khoảng giờ, vị trí và sự việc không được cảnh báo. Người duyệt đối chiếu sổ trực và đoạn hình hợp lệ còn được phép sử dụng.
- **Đầu ra**
  Tạo phiếu nguồn “Giáo viên báo”. Ca đã xác minh được tính vào số bỏ sót. Nếu đủ hình, đề xuất mẫu dương và hủy mẫu bình thường trùng thời gian.
- **Điều kiện đạt**
  Không có clip vẫn ghi nhận ca bỏ sót để đánh giá. Không tạo video giả hoặc suy đoán nhãn từ ghi chú. Hai báo cáo trùng chỉ tính một sự việc.

#### TH10. Đã nhận hoặc chưa rõ

- **Tình huống**
  Người trực bấm “Đã nhận”, “Không chắc” hoặc gửi ý kiến khác với người đã duyệt.
- **Đầu ra**
  Giữ trạng thái đang xử lý hoặc chuyển người duyệt độc lập. Phân biệt trạng thái tiếp nhận, kết luận nghiệp vụ và quyền dùng làm mẫu.
- **Điều kiện đạt**
  Ca chưa duyệt, chỉ đã nhận, có tranh chấp, quá hạn chưa kết luận hay lỗi thiết bị đều không vào tập học. Không suy diễn im lặng của người dùng là báo nhầm.

#### TH11. Sửa hoặc rút nhãn

- **Tình huống**
  Người có quyền sửa kết luận, ghi lý do và xác nhận lại. Quản trị có thể loại mẫu không phù hợp.
- **Đầu ra**
  Lưu lịch sử sửa, nhãn mới nhất và các đợt học bị ảnh hưởng. Loại phiên bản nhãn cũ khỏi hàng chờ. Đánh dấu bản đã học cần đánh giá lại.
- **Điều kiện đạt**
  Đổi “Báo nhầm” thành “Xác nhận sự cố” chỉ còn một nhãn hiệu lực cho loại đó. Nếu bản thử dùng nhãn sai, dừng duyệt, tạo lại và kiểm định lại.

### III. Từ phản hồi đến phiên bản mô hình mới

#### TH12. Kiểm tra quyền và chất lượng

- **Tình huống**
  Trước khi tạo mẫu, hệ thống kiểm tra quyền dùng cho huấn luyện, hạn lưu, nguồn, nhãn đã duyệt và độ đầy đủ của đoạn hình.
- **Đầu ra**
  Mỗi phiếu có trạng thái riêng như “Chờ duyệt”, “Chờ clip”, “Đủ điều kiện” hoặc “Loại”, kèm lý do. Chỉ giữ dữ liệu cần thiết trong trường, đã che mặt và không có âm thanh.
- **Điều kiện đạt**
  Cho phép giám sát không mặc nhiên cho phép học lại. Clip hỏng, quá ngắn, thiếu ngữ cảnh hoặc không đạt kiểm tra riêng tư phải bị loại. Phiếu nghiệp vụ vẫn giữ kết luận.

#### TH13. Kho mẫu của camera

- **Tình huống**
  Quản trị xem mẫu mới của một camera theo góc quay, khung giờ, loại sự việc, nguồn nhãn và trạng thái. Kho mẫu mới tách riêng khỏi bộ dữ liệu ban đầu.
- **Đầu ra**
  Mỗi mẫu có mã sự kiện, hồ sơ và góc quay, giờ, dự đoán gốc, nhãn đã duyệt, phiên bản nhãn, tham chiếu clip, hạn lưu và đợt học nếu có.
- **Điều kiện đạt**
  Tổng số mẫu hợp lệ khớp danh sách. Không đếm nhiều lần các ảnh cùng một sự việc. Hiển thị rõ “Đã lưu phản hồi”, “Đã dùng để huấn luyện” và “Bản đang áp dụng”.

#### TH14. Chuẩn bị đợt học tự động

- **Tình huống**
  Quản trị đặt lịch, số mẫu tối thiểu theo loại và độ phủ khung giờ. Đến lịch, hệ thống kiểm tra dữ liệu mới và lập danh sách mẫu hợp lệ.
- **Đầu ra**
  Khi chưa đủ dữ liệu, hiển thị số mẫu còn thiếu và tiếp tục giám sát như cũ. Chỉ xếp lịch huấn luyện khi đủ điều kiện. Không yêu cầu bổ sung tập dữ liệu gốc.
- **Điều kiện đạt**
  Chưa cấu hình mức tối thiểu, thiếu nhóm so sánh hoặc không có thay đổi thì không huấn luyện lại. Chỉ có ảnh bình thường vẫn có thể xây hồ sơ bối cảnh, chưa đủ để đổi bộ nhận diện sự cố.

#### TH15. Tạo bản thử cho một camera

- **Tình huống**
  Máy huấn luyện nội bộ dùng bản hiện tại làm điểm bắt đầu, kết hợp mẫu mới đã duyệt với tập neo gồm các ví dụ cũ. Gom theo sự việc và lọc trùng trước khi chia tập.
- **Đầu ra**
  Xuất bản thử riêng cho camera cùng danh sách mẫu, phiên bản gốc và báo cáo trùng lặp. Không ghi đè dữ liệu, trọng số hoặc ngưỡng mặc định.
- **Điều kiện đạt**
  Không để mẫu cùng nguồn lọt giữa tập học và tập đánh giá. Chỉ chọn ngưỡng trên tập hiệu chỉnh. Không dùng tập kiểm tra khóa hoặc bộ kiểm định chuẩn để huấn luyện.

#### TH16. Xóa mẫu hết hạn

- **Tình huống**
  Đến hạn 30 ngày tính từ lúc thu, hoặc khi quyền sử dụng bị thu hồi sớm hơn, hệ thống loại mẫu khỏi các đợt học tiếp theo.
- **Đầu ra**
  Ghi kết quả xóa ảnh, clip, nhãn xuất, tệp tạm và đặc trưng liên quan tới mẫu. Báo số lỗi, đợt học bị ảnh hưởng và việc cần xử lý tiếp.
- **Điều kiện đạt**
  Thử một mẫu 29 ngày, một mẫu 31 ngày và một mẫu bị rút quyền. Chỉ mẫu còn hạn và quyền mới dùng được. Xóa mẫu không tự xóa ảnh hưởng đã có trong trọng số.

### IV. Đo độ chính xác, phê duyệt và khôi phục

#### TH17. So sánh với bản đang chạy

- **Tình huống**
  Kỹ sư đánh giá hai bản trên cùng bộ kiểm định chuẩn độc lập và các ca tại địa điểm mới chưa dùng để học. Tách riêng từng loại sự cố và từng khung giờ.
- **Đầu ra**
  Bảng so sánh số ca thật, phát hiện đúng, bỏ sót, báo nhầm, tỷ lệ phát hiện ca thật, tỷ lệ báo nhầm và số mẫu mỗi nhóm. Ghi nguyên nhân khi chưa đủ dữ liệu.
- **Điều kiện đạt**
  Theo quy chuẩn dự án, chặn nếu tỷ lệ phát hiện trên bộ chuẩn giảm hơn 1 điểm phần trăm hoặc tỷ lệ báo nhầm tăng. Thiếu ca thật hoặc ca âm để kiểm tra thì giữ bản cũ.

#### TH18. Chạy thử im lặng 7 ngày

- **Tình huống**
  Bản thử chấm cùng tình huống với bản đang chạy. Giám thị đối chiếu các ca hai bản đánh giá khác nhau với sổ trực, kể cả ca cả hai cùng bỏ sót.
- **Đầu ra**
  Báo cáo theo ngày của camera gồm giờ quan sát, báo đỏ giả, ca bỏ sót, độ trễ và tải thiết bị. Bản thử không được làm chậm giám sát hoặc tự gửi cảnh báo.
- **Điều kiện đạt**
  Bản thử không phát chuông hoặc gửi bù. Không tính thời gian mất hình là thời gian không có lỗi. Thiếu ca đối chiếu thì kéo dài theo dõi. Đợt 7 ngày này tách khỏi thử trường 14 ngày học.

#### TH19. Duyệt bản mới cho camera

- **Tình huống**
  Sau khi qua kiểm định và chạy thử, quản trị xem kết quả rồi chọn áp dụng cho đúng hồ sơ, tiếp tục theo dõi hoặc từ chối.
- **Đầu ra**
  Ghi quyết định, lý do, thời điểm, người duyệt và phiên bản thực sự đã nạp. Màn hình hiện “Đang áp dụng” sau khi chạy thử thành công trên thiết bị đích.
- **Điều kiện đạt**
  Chỉ thay khi có cải thiện đo được, không tăng ca nghiêm trọng bị bỏ sót và đủ điều kiện TH17. Thiếu bằng chứng, chưa duyệt, sai góc quay hoặc nạp lỗi thì giữ bản đang dùng.

#### TH20. Quay về bản ổn định

- **Tình huống**
  Sau khi áp dụng, quản trị theo dõi báo sai và bỏ sót. Nếu chất lượng giảm, tạm dừng học và chọn khôi phục bản đã duyệt.
- **Đầu ra**
  Luôn giữ bản mặc định ban đầu. Khi đủ lịch sử, giữ thêm hai bản đã duyệt gần nhất. Khôi phục đồng bộ mô hình và ngưỡng, ghi thời điểm và kết quả.
- **Điều kiện đạt**
  Thử khôi phục sau khi phát hiện ca bỏ sót mới. Phiếu trực ban và phản hồi không mất. Nếu không có bản cũ phù hợp, dùng bản nền đã xác thực và yêu cầu đánh giá lại.

## 7. Chạy thử và bàn giao

Các bằng chứng cần có trước khi mở cảnh báo chính thức hoặc chuyển sang thương mại.

### CN23.2 · Chạy thử im lặng thực sự

**P0** · Sửa lỗi · US11 PCN05 TC-11

- **Người dùng và tình huống**
  Người được phân quyền bật chế độ chạy thử trước khi đưa cảnh báo đến giáo viên.
- **Đầu ra**
  Màn hình có nhãn “Chạy thử im lặng”. Hệ thống vẫn ghi sự kiện thử, bằng chứng mờ và kết quả để đối chiếu. Không phát chuông, gửi thông báo nghiệp vụ, chuyển ca tự động hoặc gửi bù các ca thử khi thoát chế độ. Kênh lỗi thiết bị vẫn hoạt động.
- **Điều kiện đạt**
  Tạo ca đỏ, vàng, té ngã và mất camera. Số lần gọi kênh nghiệp vụ bằng 0, có đủ bản ghi thử và thông báo kỹ thuật đúng nơi. Thử trên web, điện thoại và sau khi khởi động lại.

### CN23.3 · Đối chiếu 14 ngày học và xin bật cảnh báo

**P1** · Quy chuẩn · US10 US11 PCN05 TC-11

- **Người dùng và tình huống**
  Mỗi ngày học, người được phân công đối chiếu phiếu thử với sổ sự việc và báo cáo bỏ sót của giáo viên. BGH xem xét toàn kỳ.
- **Đầu ra**
  Biên bản từng ngày ghi giờ có hình, ca thật, đỏ giả, ca bỏ sót, hàng vàng, ca vượt trần và gián đoạn. Bản tổng hợp có số ngày hợp lệ, trung bình đỏ giả, mục chưa đạt và quyết định có người duyệt.
- **Điều kiện đạt**
  Đủ 14 ngày học có dữ liệu, đối chiếu toàn bộ ca bỏ sót, không tính ngày mất quan sát là 0 báo giả. Theo mốc đề xuất ≤0,6 đỏ giả mỗi ngày thì tối đa 8 ca trong 14 ngày. Chỉ bật chính thức sau phê duyệt bằng văn bản.

### CN03.3 · Kiểm kê quyền sử dụng trước khi thương mại hóa

**P2** · Bản v2 · US08 US17 PCN14

- **Người dùng và tình huống**
  Chủ dự án rà soát nguồn mã, dữ liệu, mô hình, trọng số và quyền sử dụng với người phụ trách phù hợp.
- **Đầu ra**
  Bảng kê từng thành phần, phiên bản, nguồn, bằng chứng quyền sử dụng, mục đích được phép, hạn chế, người rà soát và phương án thay thế. Tách danh mục nghiên cứu, thử nghiệm và phát hành thương mại.
- **Điều kiện đạt**
  Mỗi thành phần trong gói phải đối chiếu được với hồ sơ. Mục chưa rõ quyền được đánh dấu chờ xử lý, chưa phê duyệt cho mục đích thương mại. Thay mô hình phải kiểm định lại chất lượng và hiệu năng.

## Hồ sơ nghiệm thu

| Mã | Phép thử | Minh chứng cần giao | Điều kiện cần kiểm tra |
|---|---|---|---|
| TC-01 | Tải camera | Biểu đồ FPS, lỗi giải mã, số kết nối gốc và luồng rớt trong giờ đông. | 1 camera, 1 FPS khi vắng, 12 FPS khi có hoạt động, một phiên gốc, không rớt luồng hoặc vỡ hình. |
| TC-02 | Độ trễ và clip | Bảng 100 sự kiện có mốc bắt đầu, gửi, nhận ảnh trên điện thoại, sẵn sàng clip, số lần thất bại. | p95 ≤3 giây tới điện thoại. Mỗi ảnh <150.000 byte. Clip đủ 6 giây trong ≤15 giây khi nguồn liên tục. |
| TC-03 | Độ bền | Nhật ký chạy 72 giờ cho thử nghiệm và 168 giờ cho bản sản phẩm, kèm đỉnh tải, đồ thị RAM, nhiệt độ, tốc độ và số lần lỗi. | RAM <5,5 GB, nhiệt độ <80°C, rò rỉ bộ nhớ ≤2%, tốc độ giảm ≤5%, không dừng bất thường. |
| TC-04 | Mất đường gửi | Đối soát mã sự kiện tạo tại máy, đã lưu, đã giao, trùng, lỗi và chờ gửi sau 24 giờ mất kết nối. | Lưu 100% sự kiện có thể tạo khi camera còn hoạt động. Giao bù đúng thứ tự, tỉ lệ giao ≥99%. |
| TC-05 | Mất điện và treo máy | Biên bản thử bộ lưu điện 1.000 VA cho Jetson, switch cấp nguồn camera và router, kèm kiểm tra phục hồi và đồng hồ. | Cả ba hoạt động ≥30 phút. Dịch vụ phục hồi ≤60 giây, không mất phiếu đã ghi. Dùng NVMe, có pin RTC và lệch giờ ≤100 ms khi đồng bộ. |
| TC-06 | Sự cố thiết bị | Bảng giờ gây lỗi, giờ phát hiện, nơi nhận và giờ khôi phục từng loại lỗi, gồm xoay camera 15–30°. | Nhịp 30 giây, báo mất liên lạc ≤2 phút, che hoặc xoay camera ≤60 giây. Đề xuất mất luồng ≤30 giây, tự nối lại ≤5 giây sau khi nguồn trở lại. |
| TC-07 | Mờ mặt | Biên bản rà soát 500 khung ảnh từ thông báo và clip, có người ở xa, mặt nghiêng và che khuất. | Số mặt được che kín chia tổng số mặt do người kiểm đếm ≥95%. Không phát hành hình gốc khi xử lý lỗi. |
| TC-08 | Quyền và cập nhật | Ma trận thao tác đúng và sai quyền, bằng chứng mã hóa, nhật ký và biên bản thử gói cập nhật. | Chặn toàn bộ thao tác trái quyền và gói không hợp lệ trong bộ thử. Truy được mọi thao tác kiểm tra, dữ liệu trên ổ không đọc được khi thiếu quyền. |
| TC-09 | Độ chính xác và dữ liệu | Bảng số mẫu, ma trận nhầm lẫn, kết quả từng nhánh và kết hợp, sai số sau xuất mô hình, nhóm khó và mức chênh giữa nhóm. | Không trùng nguồn. Với bộ độc lập, mục tiêu recall ≥85%, F1 đề xuất ≥90%, lọc đùa ≥88%, chênh giữa nhóm ≤10 điểm %. Đối chiếu 100 mẫu hợp lệ mỗi nhánh, sai số xác suất <0,01, tọa độ <2 px. |
| TC-10 | Góc quay khó | Báo cáo riêng ngược sáng, che khuất 30–50%, cầu thang, hàng cuối lớp, người đi sát nhau và ngã so với ngồi. | Mục tiêu nhận diện tư thế hàng cuối ≥80%. Đối chiếu ca báo sai do hiệu chuẩn. Phải thống nhất tiêu chuẩn riêng cho té ngã và dồn góc trước khi chấm. |
| TC-11 | Thử tại trường | Biên bản 14 ngày học sau khi xong hồ sơ, điều kiện thiết bị và kiểm tra TC-01 đến TC-10. Bảng đối chiếu với sổ sự việc. | Đề xuất ≤0,6 báo đỏ giả/ngày học, phân tích đủ các ca bỏ sót, quyết định có chữ ký trước khi bật cảnh báo. |
| TC-12 | Jetson 25 W | Kết quả đo từng mô hình TensorRT, bộ giải mã và toàn hệ thống trên Jetson Orin Nano 8 GB Super. | 4/4 mô hình thực chạy theo cấu hình yêu cầu, 1 camera 12 FPS, RAM <5,5 GB và không giảm xung do nhiệt. Ghi rõ trường hợp chạy dự phòng. |

## Phạm vi và căn cứ

**Giới hạn của bản v2**

Giữ Full Config A với 1 camera theo GEMINI.md và Excel. Các con số nhiều camera ở TC-01 và TC-12 trong tài liệu cũ không áp dụng. CN13 và CN17 thuộc US19 nằm ngoài phạm vi. Giữ tắt kênh hung khí, không phân loại theo chiều cao, không bổ sung còi hay nút phần cứng và điểm phát Wi-Fi cấu hình.

**Các mốc cần thống nhất**

Dùng F1 ≥90% theo US15 trong khoảng PCN04. Đề xuất ≤0,6 báo đỏ giả/ngày theo TC-11, thay cho khoảng 0,4–0,8 của PCN05. Đề xuất báo kỹ thuật khi mất luồng trong 30 giây theo TC-06 và cập nhật ở mốc 60 giây theo US06. Xác nhận các mốc này trước khi chấm.

**Quy tắc diễn giải**

Mỗi mã con là một phần việc đề xuất dưới mã chức năng gốc. Nhãn nguồn cho biết căn cứ chính. Câu chữ giao diện, cách lưu chi tiết và các ca kiểm thử bổ sung là đề xuất thiết kế. Trạng thái mới cần duyệt cùng hợp đồng API. Bảng kiểm hồ sơ phản ánh quy trình dự án, chưa phải kết luận pháp lý.

**Tài liệu đối chiếu**

Thiet_Ke_Chuc_Nang_ChildWatch_v2.xlsx (3 sheet), GEMINI.md, docs/API_CONTRACT.md, docs/specs/01 và 03 cùng báo cáo rà soát mã nguồn 3c608cb. Số liệu nghiệm thu là mục tiêu. CHƯA KIỂM CHỨNG TRÊN JETSON.
