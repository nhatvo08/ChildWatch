# ChildWatch · Kế hoạch nâng cấp một camera

**Đặc tả ban đầu** · Cơ sở đối chiếu là commit `61dff75`. Tài liệu mô tả đầu ra cần xây dựng. [Mở bản minh họa tương tác](MINH_HOA_1CAM.html) trong trình duyệt để thử các thao tác bằng dữ liệu giả lập. Xem [biên bản triển khai và kiểm thử](KIEM_THU_EPIC_08.md) cho kết quả hiện tại.

| Người dùng cần | Đầu ra nhìn thấy | Điều kiện nghiệm thu chính |
|---|---|---|
| Admin xem trực tiếp rõ mặt | Nút **Xem không che mặt**, dấu hiệu đang xem riêng, thời gian còn lại và nút **Che mặt lại** | Chỉ phiên vừa xác thực thay đổi. Phiên khác, ảnh, clip, báo cáo và dữ liệu học vẫn được che. |
| Có người vào vùng cấm | Phiếu khẩn **Có người vào vùng cấm · Cầu thang tầng 2**, tên camera, giờ, ảnh che mặt và nút **Đã nhận** | Một người là đủ. Phát ở khung hình đầu tiên xác định được người ở trong vùng. Không chờ điểm xô xát. |
| Xem lại nghi vấn bạo lực | Clip khoảng **15 giây**, dấu mốc ở giây thứ 8, giờ thực tế và lý do nếu thiếu đoạn | Cửa sổ bắt đầu trước sự việc 8 giây và kết thúc sau lúc bắt đầu 7 giây. Gửi cảnh báo độc lập với việc làm clip. |
| Người sử dụng hiểu phần học | Màn hình **Dạy camera** với ví dụ đã che, nút gắn nhãn, tình trạng dữ liệu, bước tiếp theo và bảng so sánh | Biết camera đang dùng bản nào, còn thiếu gì, bản thử tốt hơn ở đâu và cách quay lại. |

## 1. Trải nghiệm khi vận hành

Ví dụ minh họa cho một buổi trực tại cầu thang tầng 2.

| Giờ | Hành vi | Hệ thống phải làm |
|---|---|---|
| 09:15:12 | Chưa có dấu hiệu bất thường | Giữ tạm hình đã che mặt để có thể lấy đoạn trước sự việc. |
| 09:15:18 | Một người bước vào vùng cấm | Báo khẩn theo vùng. Người tiếp tục đứng trong vùng không làm phát chuông lặp. |
| 09:15:20 | Bắt đầu có dấu hiệu xô xát | Ghi mốc bắt đầu riêng của nghi vấn bạo lực. |
| 09:15:22 | Ví dụ máy đủ căn cứ phát phiếu xô xát | Đẩy phiếu cùng ảnh đã che, hiển thị “Đang hoàn tất clip”. Liên kết với phiếu vùng cấm, giữ hai lý do riêng. |
| 09:15:27 | Đủ phần sau sự việc | Đóng cửa sổ hình, nén nền và cập nhật cùng phiếu. Khi nén xong, có thể phát từ 09:15:12 đến 09:15:27. |
| Khi duyệt | Giám thị chọn “Đùa giỡn” cho phiếu xô xát | Kết luận vùng cấm vẫn độc lập. Mẫu đùa giỡn chỉ vào kho học khi đủ quyền và chất lượng. |

## 2. Video báo cáo bạo lực

**Mốc T** là thời điểm bắt đầu dấu hiệu của sự việc trên dòng thời gian camera. Khi chưa có người xác minh, T là ước lượng của máy và giao diện ghi “Mốc máy phát hiện”. Lúc tạo phiếu, gửi thông báo, bấm nhận và kết luận được lưu riêng.

- **Phạm vi** áp dụng ngay cho nghi vấn xô xát và đề xuất cả dồn góc để còn đủ hình trước khi giáo viên kết luận. Phiếu chỉ có té ngã hoặc vào vùng cấm tiếp tục theo chính sách clip thông thường. Khi có thêm bạo lực, liên kết phiếu bạo lực với clip 15 giây riêng. Báo thủ công quá muộn có thể không còn hình.
- **Cửa sổ** lấy `[T − 8 giây, T + 7 giây)`. Nếu T là 09:15:20 và máy báo lúc 09:15:22, lấy lại 10 giây hình đã qua và thu thêm 5 giây. Đừng cộng thêm 7 giây từ lúc thông báo hoặc từ khi sự việc kết thúc. Khi có đủ dữ liệu trước và sau, mục tiêu 15 giây với dung sai một khung hình nguồn ở tốc độ ổn định.
- **Ghi nhận đúng T** giữ thời gian khung hình nguồn đầu tiên của chuỗi nghi vấn, gắn với cặp người và lần suy luận. Dùng thời gian nguồn cho video phát lại. Tránh suy ngược T từ thời điểm tác vụ nền trả kết quả. Đồng bộ mốc nguồn với giờ hiển thị Việt Nam. Không trộn hai nguồn hoặc hai lần kết nối.
- **Bộ nhớ** giữ hình đã che theo thời gian. Độ dài lịch sử tối thiểu bằng 8 giây cộng độ trễ phát hiện và khoảng dự phòng đo trên thiết bị. Đề xuất thử 12 giây trước, đo độ trễ rồi điều chỉnh. Tại 12 hình/giây, 15 giây tương ứng 180 hình, khoảng 133 MiB nếu giữ toàn bộ ảnh BGR 672×384 chưa nén. Dùng bộ đệm có giới hạn và chia sẻ khung đã che giữa các phiếu trùng thời gian. Không lưu video gốc. Khi camera ở chế độ nghỉ, giữ đúng nhịp thời gian và báo mật độ khung thấp.
- **Đầu ra** MP4 không âm thanh, đã che mặt, cùng mã phiếu, ba ảnh xem nhanh, vạch “Bắt đầu sự việc” và nút “Xem từ đầu”. Hiển thị số giây thực có trước và sau, giờ bắt đầu, giờ kết thúc, trạng thái và khoảng mất hình. Vạch nằm ở giây thứ 8 khi đủ hình. Thiếu đầu thì đặt vạch đúng vị trí thực tế.
- **Thiếu hình** ví dụ chỉ có 3 giây trước và đủ 7 giây sau thì ghi “Có 10/15 giây · Thiếu 5 giây đầu”. Không kéo chậm, chép khung hoặc ghép đoạn khác để đủ thời lượng. Mất hình giữa clip phải chỉ rõ khoảng trống. Nếu không có hình hợp lệ, vẫn giữ phiếu và báo lý do. Không dùng clip thiếu cho học tự động.
- **Tương thích** giữ clip cũ 6 giây, đánh dấu phiên bản chính sách. Cập nhật bộ kiểm tra chất lượng học đang chỉ nhận clip 5,8–6,2 giây để xét đúng phiên bản, độ phủ trước/sau và khoảng trống. Duy trì tự xóa sau 30 ngày. Không tự tái tạo phần thiếu của clip cũ.

## 3. Admin xem trực tiếp không che mặt

Mặc định mọi người xem hình đã che. Tính năng mới là ngoại lệ chỉ cho xem trực tiếp nội bộ. Khi triển khai cần cập nhật phần quyền riêng tư trong GEMINI.md và hợp đồng API cùng lúc với kiểm thử phân quyền.

1. Admin có tài khoản cá nhân, quyền camera và quyền xem rõ mở **Giám sát → Xem không che mặt**. Hiện mục đích, lý do, bước xác thực lại và thời gian xem. Đề xuất thời hạn 5 phút mỗi lần.
2. Sau khi xác thực, chỉ khung xem của tab đó hiển thị hình rõ cùng tên tài khoản và đếm ngược. Không đổi cờ chung của camera. Nút **Che mặt lại** luôn nhìn thấy. Giữ nguyên luồng AI, điểm cảnh báo và việc ghi bằng chứng đã che.
3. Khi hết hạn, đăng xuất, khóa tài khoản, mất quyền, ẩn tab, chuyển trang hoặc mất kết nối, đóng luồng riêng và xóa khung cuối. Khi quay lại chỉ hiện hình đã che. Lỗi kiểm tra quyền phải dừng hình rõ.
4. Lịch sử ghi người xem, camera, lý do, bắt đầu, kết thúc, kết quả và lý do đóng. Chỉ dùng kết nối nội bộ đã bảo vệ. Không đưa hình rõ vào lưu tạm trên đĩa, bộ nhớ đệm trình duyệt, thông báo, nhật ký, kho huấn luyện, báo cáo hay gói triển khai. Giao diện không cung cấp ghi, tải hoặc xem lại bản gốc. Không hứa ngăn được hành vi quay lại màn hình bằng thiết bị khác.

| Đối tượng | Hình trực tiếp mặc định | Xem riêng rõ mặt | Bằng chứng lưu |
|---|---|---|---|
| Admin đủ quyền đã xác thực lại | Đã che | Chỉ tab được cấp quyền, có hạn | Đã che |
| Admin khác chưa xác thực lại, giám thị và BGH có quyền hình | Đã che | Từ chối | Đã che |
| Tài khoản không có quyền hình | Từ chối | Từ chối | Từ chối |
| Bản chạy thử và khóa truy cập dùng chung | Theo quyền thử hiện tại | Từ chối dù tên hiển thị là admin | Chỉ bản đã che |

## 4. Vùng cấm và báo ngay khi có người vào

### Thiết lập

Admin mở **Thiết lập camera → Khu vực**, lấy ảnh đã che, chọn **Vẽ vùng cấm**, chấm các góc, đặt tên và xem thử. Bản đồ có chú giải bằng chữ và đường viền. Có thể sửa, tạm tắt, xóa hoặc phục hồi bản trước. Lưu kèm mã vùng, mã góc camera, các đỉnh theo tỉ lệ ảnh, trạng thái bật, phiên bản và người sửa. Hiển thị tên vùng và thời điểm áp dụng sau khi thiết bị xác nhận.

| Loại vùng | Cách hoạt động |
|---|---|
| Giám sát thông thường | Giữ nhận diện xô xát, dồn góc và té ngã. Có người đi qua là bình thường. |
| Vùng cấm | Thêm cảnh báo khi có người đi vào. Tiếp tục phát hiện xô xát và té ngã. |
| Vùng loại trừ | Giữ nghĩa cấu hình cũ là bỏ qua phân tích tại vùng này. Không gọi đây là vùng an toàn. |

Chặn đa giác tự cắt, vượt khung hoặc vùng cấm chồng vùng loại trừ. Tránh phát hai cảnh báo bằng cách chặn hai vùng cấm chồng lấn trong phiên bản đầu. Khi đổi góc, yêu cầu vẽ hoặc xác nhận lại trước khi áp dụng. Báo rõ nếu phải dừng nguồn để lưu cấu hình như hiện nay.

### Phát hiện và xử lý

- Kiểm tra từng người theo điểm giữa hai bàn chân, dự phòng bằng trung điểm cạnh dưới khung người. Tính cả đường biên. Không đợi người thứ hai, hành vi bạo lực, thời gian đứng lại hoặc bước hậu kiểm đi cùng hướng. Giữ nguyên ngưỡng nhận diện bạo lực mặc định trong tệp cấu hình hiện hành.
- Khi vùng cấm bật, duy trì nhịp kiểm tra người đủ nhanh thay cho chế độ nghỉ 1 hình/giây. Đề xuất đo ở 12 hình/giây. Mục tiêu thử nghiệm là 95% phiếu xuất hiện trên bàn trực trong 1 giây từ khung nguồn đầu tiên có người vào. Đo giao thông báo qua mạng riêng, mục tiêu trong 3 giây khi mạng tốt. Chưa đo trên Jetson.
- Tạo một phiếu cho mỗi lượt vùng có người. Nếu đã có người bên trong khi hệ thống vừa khởi động, báo “Phát hiện người trong vùng cấm” và ghi chưa biết giờ vào. Khi có thêm người, cập nhật số người và mốc vào trên phiếu hiện tại. Không dùng nhận diện danh tính.
- Người đứng yên, đổi mã theo dõi hoặc dao động sát biên không làm tạo lại phiếu. Đề xuất xác nhận vùng trống liên tục 2 giây trước khi cho phép một lượt mới. Mất tín hiệu không được coi là vùng trống. Nhận việc không tự đóng sự việc. Khi người ra khỏi vùng, ghi giờ ra và giữ phiếu cho người trực kết luận.
- Phiếu **Vào vùng cấm** ưu tiên khẩn, có nút **Đã nhận**, **Đúng là có người vào**, **Báo nhầm**, **Chưa chắc**. Không gắn nhãn bạo lực. Không tính vào hạn mức vàng, không chặn phiếu té ngã hoặc xô xát. Chuyển dự phòng sau 60 giây chưa nhận. Khi chạy thử im lặng, chỉ hiện trên màn hình thử. Khi mất mạng, lưu giờ gốc và tránh gửi báo khẩn muộn cho ca đã xử lý.
- Báo cáo BGH tách theo tên vùng, số lượt, số đã xác minh, báo nhầm, thời gian phản hồi và thời gian không có hình. Nếu cùng xảy ra bạo lực, phân biệt số phiếu và số vụ liên kết. Không dùng số lượt vào vùng để tính số vụ bạo lực.

## 5. Màn hình Dạy camera

Trang đầu trả lời ba câu hỏi bằng tiếng Việt. **Camera đang dùng bản nào? Cần tôi làm gì? Sau khi học có tốt hơn không?** Mỗi trạng thái có một hành động chính. Đưa bộ dữ liệu, tham số, bảng đo và nhật ký kỹ thuật vào **Nâng cao**. Tách vẽ vùng khỏi luồng dạy camera.

| Bước | Người dùng thấy và làm | Kết quả cần trả về |
|---|---|---|
| 1. Duyệt ví dụ | Ảnh hoặc clip che mặt, vị trí, giờ và điều máy nghi ngờ. Chọn “Đúng sự cố”, “Đùa giỡn”, “Báo nhầm” hoặc “Chưa chắc”. Với cảnh bình thường, chọn “Bình thường” hoặc “Bỏ qua”. | Hiện “Đã lưu phản hồi” cùng lý do được dùng hoặc bị loại. Cảnh bình thường hiện chỉ có thống kê. Muốn hiển thị ảnh cần bổ sung ảnh thu nhỏ đã che khi được phép, mẫu cũ thiếu ảnh ghi rõ. |
| 2. Kiểm tra dữ liệu | Số mẫu từng nhóm, ngày đủ dữ liệu và lý do thiếu. | Ví dụ “Còn thiếu 2 tình huống đùa giỡn để đối chiếu”. Chỉ hiện số thiếu tính được từ cấu hình. Khi mức tối thiểu chưa đặt, hiện “Cần thiết lập mức tối thiểu”. |
| 3. Thử bản mới | Có đủ quyền, đủ mẫu và ngày tách biệt thì chuẩn bị bản thử. Hiện “Đang thử im lặng · ngày …/7”. | Không phát thêm chuông. Bảng so sánh dùng cùng nhóm đối chiếu và ghi rõ số mẫu, số báo nhầm, số bỏ sót, số ca đúng. Thiếu mẫu hiển thị “Chưa đủ để kết luận”. |
| 4. Quyết định | Đọc đề xuất, lý do, chọn “Giữ bản cũ” hoặc “Áp dụng bản thử” khi được phép. | Hiện phiên bản thực sự đang chạy, người duyệt, thời điểm và cách “Quay về bản trước”. Gặp lỗi vẫn dùng bản đã xác nhận. |

**Phân biệt ba việc.** Giám thị gắn nhãn trên phiếu, admin quản lý và duyệt bản thử, kỹ thuật viên xem chi tiết theo quyền. Bản học hiện tại chỉ gợi ý ưu tiên ca vàng. Học bối cảnh, quy tắc vùng cấm và bộ nhận diện bạo lực được quản lý riêng. Không đưa nhãn vùng cấm vào tập xô xát. Dữ liệu ban đầu giữ nguyên. Thời gian thử bản hỗ trợ 7 ngày tách khỏi đợt đối chiếu 14 ngày học tại trường.

## 6. Thứ tự thực hiện và bàn giao

| Bước | Phạm vi dự kiến | Đầu ra bắt buộc |
|---|---|---|
| B1. Chốt hợp đồng | GEMINI.md, docs/API_CONTRACT.md, models.py, types.ts | Ma trận quyền, phiên xem riêng, trạng thái clip theo thời gian, loại sự kiện và nhãn vùng cấm, kế hoạch đọc dữ liệu cũ. |
| B2. Clip 8 + 7 | pipeline.py, temporal.py, db.py, adaptation.py, EventPanel.tsx | MP4 đã che, mốc T, báo thiếu đoạn, ảnh nhanh, điều kiện học theo phiên bản clip. |
| B3. Vùng cấm | camera.py, dyad_tracker.py, pipeline.py, delivery.py, operations.py, giao diện vùng và báo cáo | Bản đồ, bộ quy tắc ra/vào, cảnh báo khẩn, lịch sử, thống kê, thử im lặng và phục hồi cấu hình. |
| B4. Xem riêng | access.py, stream.py, giao diện giám sát và tài khoản | Phiên rõ mặt tách biệt, thu hồi tức thời, nhật ký, kiểm thử hai người xem đồng thời và xác minh clip đã che. |
| B5. Dạy camera | CameraPanel.tsx, TrainingStudio.tsx, camera.py và adaptation.py | Bốn bước, ảnh minh họa được bảo vệ, hướng dẫn khi thiếu mẫu, so sánh và quay lui. |
| B6. Nghiệm thu | backend/tests, giao diện, gói Jetson | Báo cáo ba lượt cho từng bước, lỗi còn tồn, phiên bản triển khai và quyết định có thể thử trên thiết bị hay chưa. |

### Các phép thử bắt buộc khi triển khai

Sau từng bước, chạy bộ kiểm thử liên quan **3 lần** trên môi trường cô lập. Nếu sửa lỗi, chạy lại đủ ba lượt trên cùng phiên bản. Giữ riêng đầu vào, kết quả kỳ vọng, thực tế, độ trễ, nhật ký và mã thoát. Dùng video thử có quyền sử dụng. Không đưa hình rõ mặt vào biên bản hoặc Git.

| Mã | Tình huống | Kết quả bắt buộc |
|---|---|---|
| T01 | Admin mở hình rõ, đồng thời giám thị và tab admin khác đang xem | Chỉ tab vừa xác thực rõ mặt. Tải lại, hết hạn, mất quyền hoặc rời tab đều đóng hình rõ. |
| T02 | Admin xem rõ khi xảy ra xô xát | Luồng chung, ảnh, clip, thông báo, giao diện Dạy camera và báo cáo không lộ mặt. Không có tệp gốc tải xuống. |
| T03 | T là 09:15:20, báo lúc 09:15:22 và thay đổi độ trễ | Clip đủ luôn từ 09:15:12 đến 09:15:27. Phát cảnh báo trước lúc hoàn tất clip. |
| T04 | Vừa mở camera, mất hình giữa đoạn, dừng nguồn sớm, đổi nguồn, hai ca gần nhau | Đúng mã phiếu, thiếu đâu nêu đó, không lấp hình hoặc lẫn nguồn. Clip cũ vẫn xem được. |
| T05 | Một người vào, đứng lại, thêm người, ra hẳn và quay lại | Báo ngay lần đầu, cùng một phiếu trong lượt, tạo phiếu mới khi vào lại sau xác nhận trống. |
| T06 | Qua sát biên, có che khuất, camera mất và nối lại, đổi góc | Không phát lặp do rung, không xác nhận vùng trống từ mất hình. Cấu hình sai góc bị vô hiệu hóa. |
| T07 | Đã đủ hạn mức vàng, đồng thời vào vùng cấm và té ngã hoặc xô xát | Mỗi loại vẫn được xử lý độc lập. Không bỏ cảnh báo khẩn. Báo cáo BGH đúng từng loại. |
| T08 | Chưa cấp quyền học, thiếu mẫu, nhãn bị sửa, bản thử kém, bản đủ điều kiện | Chỉ hiện thao tác phù hợp, nêu lý do, chặn bản kém, cho quay lui. Vùng cấm giữ quy tắc độc lập. |
| T09 | Dùng điện thoại, máy tính bảng và máy tính | Hoàn thành duyệt mẫu, xem clip và xử lý phiếu bằng bàn phím hoặc cảm ứng. Người thử mô tả đúng tác dụng của nút áp dụng. |
| T10 | Thiết bị 25 W, giám sát một camera, xem riêng đồng thời, tạo clip, mạng chập chờn | Đo tốc độ hình, RAM, nhiệt, độ trễ, thời lượng clip, khả năng gửi bù và phục hồi. Đo ba lượt trên Jetson và theo dõi liên tục 24 giờ trước khi kết luận. |

**Điều kiện dừng phát hành** gồm lộ hình rõ, bỏ sót lượt vào vùng cấm trong bộ nghiệm thu, clip sai mốc khi nguồn đủ, tự áp dụng bản chưa duyệt hoặc giảm chất lượng nhận diện cũ. Kiểm thử thêm trên dữ liệu độc lập vì [biên bản trước](KIEM_THU_1CAM.md) ghi nhận clip đùa giỡn tạo phiếu vàng ở 2/3 lượt. Các con số 5 phút, 2 giây, độ trễ và bộ đệm là đề xuất để thử. **CHƯA KIỂM CHỨNG TRÊN JETSON.**
