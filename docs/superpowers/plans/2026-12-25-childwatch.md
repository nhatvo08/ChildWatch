# Kế hoạch triển khai ChildWatch từ phòng lab đến thí điểm

> **Dành cho tác nhân thực hiện** — Dùng `superpowers:executing-plans` để làm tuần tự. Dấu `[ ]` chỉ việc chưa hoàn thành. Mỗi ca nhận một mục đang mở, đọc kết quả ca trước và ghi lại bằng chứng trước khi đánh dấu.

**Mục tiêu** — Kiểm chứng trên thiết bị thật khả năng phát hiện tình huống cần giáo viên xem xét, đo báo nhầm và ca bỏ sót trước khi đề xuất vận hành.

**Kiến trúc** — Đề xuất bắt đầu bằng SafeCam-Orin Lite vì kho đã có quy trình 7 bước cho bản này. R7000 dùng để huấn luyện và xuất ONNX. Jetson nhận RTSP qua MediaMTX, xử lý tư thế và tương tác theo cặp, làm mờ ảnh rồi chuyển sự kiện trong mạng nội bộ.

**Công nghệ dự kiến** — Python, pytest, PyTorch, ONNX, TensorRT FP16, JetPack 6.x, GStreamer, ByteTrack, YuNet, FastAPI, SQLCipher và systemd.

**Tài liệu đối chiếu** — [Quy trình Lite](../../../quy_trinh_tinh_gon.md) quy định phạm vi lab. [Cấu hình A, mục 2](../../../core/01_KE_HOACH_TONG_THE_CAU_HINH_A_JETSON_ORIN_NANO.md) mô tả JSON 2.0. [Quy chuẩn, mục 8](../../../core/03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md) quy định điều kiện bàn giao. [Tổng quan](../../../core/00_TONG_QUAN_KIEN_TRUC_PHAN_CUNG_VA_LUAN_DIEM_THUYET_PHUC.md) và [cấu hình B](../../../core/02_KE_HOACH_TONG_THE_CAU_HINH_B_R7000_VA_EDGE_SERVER.md) là cơ sở so sánh khi thay đổi quy mô.

## Ràng buộc chung

- Kế hoạch tính từ mốc Git `b224065`. Các đường dẫn mã và lệnh kiểm thử bên dưới là **đề xuất cần tạo**, tính từ gốc kho. Hiện chưa có kết quả đo trên Jetson trong kho.
- Mọi commit trên `docs/childwatch-implementation-plan`. Chỉ đưa thay đổi vào `main` qua PR. Mã P00–P08 dùng để tra lịch sử giữa các ca. Giữ nguyên cả năm tài liệu từ `b224065`, kể cả đường dẫn và định dạng. Viết bổ sung trong tệp mới.
- Dữ liệu lab dùng mẫu tổng hợp hoặc người lớn đã đồng thuận theo mục 3 của quy chuẩn. Không dùng trẻ em diễn tập. Không đưa video, ảnh, trọng số, khóa, URL camera, hồ sơ cá nhân hay log thực vào Git.
- Xử lý tại chỗ, tắt âm thanh, không định danh sinh trắc học. Chỉ người có thẩm quyền xác minh sự kiện. Luôn khởi động thử với `shadow_mode: true`, tắt còi và chặn thông báo nghiệp vụ.
- Dự kiến 11 tuần theo Lite nếu đủ thiết bị, dữ liệu và phê duyệt. Ghi **chưa đo** khi thiếu bằng chứng. Dời mốc phụ thuộc khi một điều kiện chưa đạt.

## Năm tình huống cần kiểm tra kỹ

1. Một người, hành lang hoặc buổi quay xuất hiện ở hai tập dữ liệu làm sai kết quả đánh giá (P02).
2. Mất một camera, sau đó tracker dùng lại ID cũ và ghép nhầm lịch sử (P04–P05).
3. Cửa sổ đầu tiên thiếu lịch sử hoặc dùng khung tương lai làm sai độ trễ (P05).
4. Lỗi làm mờ hoặc khởi động lại khi mất mạng làm lọt ảnh gốc hay gửi trùng (P06).
5. Ngày nghỉ, ngày chạy thiếu hoặc khởi động lại làm đủ 14 ngày trên giấy hay phát cảnh báo sớm (P08).

---

## Thứ tự và điểm dừng

| Tuần dự kiến | Việc và phụ thuộc | Kết quả để đi tiếp |
| --- | --- | --- |
| Đầu tuần 1 | P00, nhóm dự án | Chọn phạm vi lab và thống nhất cách đo |
| 1–2 | P01 thiết bị, P02 mô hình, sau đó P03 | Gate 1 có cấu hình camera đo được |
| 3–5 | P04 video → P05 suy luận → P06 sự kiện | Chạy xuyên suốt bằng dữ liệu lab |
| 6–8 | P07, nhóm kiểm thử và người phụ trách dữ liệu | Gate 2 có 8 biên bản và danh sách phần còn thiếu so với bản đầy đủ |
| 9–11 hoặc muộn hơn | P08, nhà trường và nhóm vận hành | Gate 3 đủ 14 **ngày học** hợp lệ và quyết định bằng văn bản |

### P00 · Chốt phạm vi và cấu hình thử nghiệm

**Đầu vào** — SOP-01 đến SOP-07 và danh sách thiết bị thực có. **Đầu ra** — `docs/pham-vi-lab.md`, `configs/config.orin_lite.yaml`, `src/config.py`, `tests/test_config.py`, `pyproject.toml` và `.gitignore`.

- [ ] Ghi trong biên bản số camera, cự ly, thiết bị mượn được, người phụ trách dữ liệu và người duyệt. Đề xuất Lite cho 3–12 m, một luồng để thử, hai luồng ở 12 FPS để đo, tối đa ba sau Gate 1. Nếu cần trên bốn camera hoặc tầm xa hơn, đối chiếu cấu hình B và lập lại ngân sách trước P01.
- [ ] Chốt ngưỡng trước khi xem tập kiểm thử. Đề xuất dùng đầu trên của khoảng LT-07, Recall ≥ 85% và lọc đùa giỡn ≥ 88%. Ghi ngưỡng báo đỏ giả theo cụm, đề xuất ≤ 0,6 lần/ngày học theo TC-11 cấu hình A.
- [ ] Khai báo nhóm phụ thuộc `test` trong `pyproject.toml` và chạy `python -m pip install -e ".[test]"` trong môi trường Python sạch. Viết `test_lite_defaults` và `test_reject_unsafe_config`. Kiểm tra `assert cfg["device"]["shadow_mode"] is True` và `pytest.raises(ValueError)` khi bật âm thanh hoặc tắt chế độ thử trong cấu hình lab.
- [ ] Chạy `python -m pytest -q tests/test_config.py` để thấy thiếu bộ nạp cấu hình. Tạo `load_lab_config(path: Path) -> dict` theo mẫu Lite mục 6.2, bật K/B, tắt F/W, video 2B và MP4. Dùng địa chỉ loopback giả. Loại dữ liệu, mô hình, DB, log và bí mật khỏi Git.
- [ ] Chạy lại hai kiểm thử và kiểm tra `git status --short` chỉ liệt kê các tệp dự kiến. Khi đạt, ghi commit `chore(lab): P00 thiết lập cấu hình thử nghiệm an toàn`.

### P01 · Chuẩn bị Jetson theo SOP-01

**Tạo** `scripts/01_setup_jetson_headless.sh` và `tests/test_jetson_setup.py`. Đầu vào là thiết bị đã xác định ở P00, đầu ra là kết quả kiểm tra từng điều kiện.

- [ ] Viết `test_reject_non_nvme` dùng kết quả `lsblk` giả lập thẻ nhớ, yêu cầu `assert result.returncode != 0`. Chạy `python -m pytest -q tests/test_jetson_setup.py` và xác nhận thiếu script.
- [ ] Chuẩn bị JetPack 6.x headless trên NVMe ≥ 256 GB và pin RTC. Viết chế độ `--check` chỉ đọc, đối chiếu ổ gắn tại `/` và `/var/lib/safecam`, mode 25 W thực tế, RTC, độ lệch NTP < 100 ms và RAM sau khởi động < 1 GB.
- [ ] Chạy lại kiểm thử và `bash scripts/01_setup_jetson_headless.sh --check` trên Jetson. Lưu kết quả cùng phiên bản phần mềm ngoài Git. Khi cả hai đạt, commit `chore(edge): P01 kiểm tra môi trường Jetson trước khi đo`.

### P02 · Kiểm tra dữ liệu và xuất mô hình theo SOP-02

**Tạo** `scripts/check_dataset.py`, `scripts/export_models.py`, `tests/test_models.py` và `docs/model-card.md`. R7000 nhận dữ liệu có nguồn gốc, trả về bộ ONNX cùng thông tin phiên bản cho P03.

- [ ] Viết `test_split_disjoint` với từng trường trùng người, buổi, hành lang và ảnh gần trùng. Yêu cầu `assert check_split(rows)` trả danh sách lỗi khi có trùng và `assert check_split(clean) == []`. Chạy `python -m pytest -q tests/test_models.py` trước khi tạo hàm.
- [ ] Cài `check_split(rows: list[dict]) -> list[str]` với metadata và pHash/dHash. Tách train, validation và tập kiểm thử khóa. Ghi riêng quyền dùng dữ liệu, mã và trọng số. Chỉ dùng nhóm A đã xác minh cho bản thương mại.
- [ ] Xác nhận có mã huấn luyện và checkpoint DyadGCN-Lite. Nếu thiếu, đưa khâu chuẩn bị dữ liệu ở P07 lên trước khi huấn luyện, bổ sung `src/training/dyadgcn.py` và `scripts/train_dyad.py`. Kiểm thử `assert model(batch).shape == (len(batch), 2)` trước khi huấn luyện. Có thể thử kết nối bằng đầu ra giả, giữ Gate 1 ở trạng thái chưa đo.
- [ ] Xuất `pose_672x384.onnx` với đầu vào `images[B,3,384,672]`, `B=1..3`, `dyadgcn_lite.onnx` nhận `[B,C,T,17,2]` và `yunet_mit.onnx`. Ghi C, T (36 hoặc 48), thứ tự khớp, hai lớp đầu ra, opset và SHA-256 từng tệp vào Model Card.
- [ ] Chạy lại kiểm thử và `python scripts/export_models.py --verify`. Cả ba qua `onnx.checker`, so đầu ra với bản nguồn, sai số tuyệt đối lớn nhất của DyadGCN < 1e-4, không trùng tập. Commit `feat(models): P02 kiểm tra tách tập và đầu ra ONNX`.

### P03 · Chọn số camera bằng Gate 1 theo SOP-03

**Tạo** `scripts/02_build_trt_engines.sh`, `scripts/gpu_budget.py` và `tests/test_gpu_budget.py`. Dùng kết quả P01 và bộ ONNX P02 đúng phiên bản.

- [ ] Viết `test_budget_boundary` cho `budget_ms(fps: int, pose_p95: float, gcn_p95: float, calls: int) -> float`. Chạy `python -m pytest -q tests/test_gpu_budget.py` trước khi cài hàm.

```python
assert budget_ms(10, 64, 10, 6) == 700
assert budget_ms(10, 64, 10, 7) > 700
```

- [ ] Tính `fps × pose_p95(batch) + calls × gcn_p95` theo ms/giây. Báo cả giả định 6 lượt/giây của SOP-03 và tải thực. Đếm lượt suy luận lặp theo bước trượt 0,5 giây. Top-8 là số cặp được giữ, không giới hạn số lượt gọi trong một giây.
- [ ] Chạy lại kiểm thử. Trên Jetson chạy `bash scripts/02_build_trt_engines.sh`, biên dịch Pose và DyadGCN FP16 tại chỗ, đo `trtexec` cho batch 1/2/3 cùng `tegrastats`. Đối chiếu 100 mẫu ONNX và TensorRT, đề xuất sai số Pose < 2 px và xác suất lệch < 0,01.
- [ ] Lưu p95 từng lô, FPS, RAM, nhiệt và phiên bản. Chỉ chọn cấu hình ≤ 700 ms/giây, RAM < 3,5 GB, nhiệt < 75 °C, không giảm xung. Nếu 3 × 12 trượt, thử 2 × 12 hoặc 3 × 10. Nếu vẫn trượt, giảm tải và đo lại. Commit `perf(edge): P03 đo tải TensorRT và chọn cấu hình camera`.

### P04 · Kiểm tra luồng hình theo SOP-04

**Tạo** `configs/mediamtx.yml`, `src/ingest/stream.py` và `tests/test_stream.py`. Số nguồn và FPS lấy từ P03.

- [ ] Viết `test_reconnect_isolated` ngắt nguồn A trong 15 giây. Kiểm tra `assert a.epoch > old_epoch` và `assert b.epoch == original_b_epoch` khi A nối lại. Chạy `python -m pytest -q tests/test_stream.py` trước khi cài bộ đọc.
- [ ] Tạo `frames(camera_id: str) -> Iterator[Frame]`. Mỗi khung có `camera_id`, `epoch` của lần kết nối, thời gian và ảnh. Một phiên RTSP gốc mỗi camera, H.264, GOP 1–2 giây, NVDEC liên tục. Dùng VIC để đổi kích thước về 672×384. Bộ đệm RAM chỉ giữ tối đa 12 ảnh gốc/camera trong 6 giây.
- [ ] Chạy lại kiểm thử rồi phát lặp 30 phút qua MediaMTX trên thiết bị đích. Không vỡ hình, CPU < 35%, A tự nối lại trong ≤ 15 giây, B liên tục. Commit `feat(ingest): P04 cách ly kết nối và bộ đệm từng camera`.

### P05 · Từ tư thế đến quyết định theo SOP-05.1–5.2

**Tạo** `src/perception/pairs.py`, `src/temporal/decision.py`, `tests/test_pairs.py` và `tests/test_decision.py`. Dùng khung P04 và engine P03.

- [ ] Viết `test_pair_scope` với `assert pair_key("A", 1, 2, 7) == pair_key("A", 1, 7, 2)`. Đổi camera hoặc `epoch` phải cho khóa khác. Chạy `python -m pytest -q tests/test_pairs.py` trước và sau khi cài.
- [ ] Cài `pair_key(camera_id: str, epoch: int, a: int, b: int) -> tuple[str, int, int, int]`. Ghép Pose 17 khớp, vùng loại trừ và ByteTrack, giữ Top-8 theo ưu tiên. Dùng Torso-Scale ở cầu thang, chỉ dùng Homography đã hiệu chuẩn trên sàn phẳng ≤ 12 m. K theo động năng, B theo ép góc hoặc vây ≥ 3 giây. Commit khi đạt `feat(perception): P05 tách cặp theo camera và lần kết nối`.
- [ ] Viết `test_no_future_frames`, `test_play_veto`, `test_two_windows`. Khung sau mốc xét không được đổi kết quả. Đi song song sau va chạm phải trả `PLAY_VETOED`, một lần điểm cao không được trả `RED_CONFIRMED`. Chạy `python -m pytest -q tests/test_decision.py` và xác nhận thiếu bộ quyết định.
- [ ] Cài `decide(history: list[Sample], now_s: float) -> str` với T của P02. SOP-05 mô tả 1,5 giây trước cộng 1 giây sau chỉ đủ 2,5 giây. Đề xuất lấy 3,2 giây **kết thúc tại mốc xét**, bước 0,5 giây. Nếu thiếu lịch sử, đánh dấu chưa đủ dữ liệu. Không lấy khung tương lai. Xác nhận đỏ cần hai cửa sổ, dấu hiệu bất đối xứng và không bị loại sau 1,5 giây quan sát.
- [ ] Chạy lại cả hai tệp kiểm thử ở 10 và 12 FPS. Ghi riêng thời điểm bắt đầu hành vi, kích hoạt K/B và nhận thông báo để thấy cả thời gian chờ kênh B. Commit `feat(temporal): P05 kiểm chứng hai cửa sổ theo thời gian thực`.

### P06 · Bảo vệ ảnh, chuyển sự kiện và giám sát theo SOP-05.3

**Tạo** `src/privacy/redact.py`, `src/notify/outbox.py`, `src/ops/health.py`, `deploy/systemd/{mediamtx,safecam-lite}.service`, `tests/test_delivery.py` và `tests/test_health.py`.

- [ ] Viết `test_no_raw_fallback` và `test_retry_idempotent`. Khi làm mờ lỗi, kiểm tra `assert saved_images == sent_images == []`. Sau mất mạng và khởi động lại, bên nhận chỉ thấy một bản mỗi `event_id`. Chạy `python -m pytest -q tests/test_delivery.py` trước và sau khi cài.
- [ ] Cài `redact(frame: Frame) -> bytes | None` với YuNet ≥ 0,15 hợp vùng đầu–vai mở rộng 35%. Chỉ chuyển ảnh đã che. Khi lỗi, ghi lỗi kỹ thuật và chặn ảnh. Kiểm tra ba mốc −0,5 / +1 / +2,5 giây. Không ghi ảnh gốc ra tệp tạm.
- [ ] Cài `enqueue(event: dict, images: list[bytes]) -> None` cho JSON 2.0 và ba ảnh đã che. Chỉ gửi đỏ khi được phép. Giữ `YELLOW_LOG` nội bộ tối đa 15 mục/ngày/cụm, không xuất như `YELLOW_REVIEW`. Đề xuất bỏ `scores.videomae_small` và dùng `privacy.clip_state = "disabled"` sau khi bên nhận xác nhận tương thích. Không để sự kiện thử nằm trong hàng chờ gửi thật.
- [ ] Kiểm tra TLS 1.3, `no-store`, SQLCipher ≥ 24 giờ, gửi lại theo thứ tự và tự xóa bằng chứng sau 14–30 ngày. Thử tải bằng thiết bị nhận giả lập trong lab. Khi đạt, commit `feat(notify): P06 chặn ảnh gốc và chống gửi lặp khi mất mạng`.
- [ ] Viết `test_health_deadlines` với đồng hồ giả, chạy `python -m pytest -q tests/test_health.py`. Cài `health_alerts(now_s: float, state: Health) -> list[str]` cho nhịp 30 giây, kiểm tra mất nhịp, mất RTSP và lệch camera theo LT-05 trên kênh kỹ thuật riêng. Kiểm tra bộ giám sát còn nhận biết được khi hộp tắt.
- [ ] Chạy lại kiểm thử, thử dừng tiến trình trong lab và xác nhận systemd khôi phục ≤ 60 giây. Commit `feat(ops): P06 giám sát thiết bị và phục hồi dịch vụ`.

### P07 · Nghiệm thu phòng lab theo SOP-06, Gate 2

**Tạo** `scripts/03_run_lab_tests.py`, `tests/test_lab_report.py` và `docs/mau-bien-ban-lab.md`. Dùng đúng cấu hình, bản mô hình và commit đã đo. Nếu tinh chỉnh hoặc đổi mô hình, chạy lại P02–P03 và các bài bị ảnh hưởng trên phiên bản mới.

- [ ] Viết `test_missing_evidence_blocks_gate` với `assert not lab_passed(seven_results)`. Chạy `python -m pytest -q tests/test_lab_report.py` trước khi tạo `lab_passed(results: dict) -> bool`. Chỉ trả đúng nếu đủ tám mã đạt, cùng phiên bản và có bằng chứng.
- [ ] Chuẩn bị dữ liệu theo mục 3 của quy chuẩn, dự kiến 400–500 clip cho pilot và khoảng 100 clip kiểm thử tách biệt. Báo cáo số mẫu theo lớp, F1, Recall, tỷ lệ lọc đùa, sai số theo điều kiện và khoảng tin cậy. Không chỉnh ngưỡng trên tập kiểm thử khóa.
- [ ] Chạy lại kiểm thử và `python scripts/03_run_lab_tests.py --report`. Nhập biên bản các bài cần người quan sát. Thiếu phép đo phải báo chưa đo và trả mã thoát khác 0.

| Mã Lite | Đối chiếu bản đầy đủ | Bằng chứng cần có để đánh dấu đạt Lite |
| --- | --- | --- |
| LT-01 | TC-01, TC-12 | Đúng FPS ở tải đỉnh, 0% vỡ hình, RAM < 4 GB, SoC < 80 °C |
| LT-02 | TC-02 | 100 sự kiện, p95 từ khung khởi phát tới hiển thị ≤ 3 giây, JSON và 3 ảnh < 150 KB |
| LT-03 | TC-03 | Chạy thử 24 giờ rồi chốt 72 giờ, tăng RAM ≤ 2%, giảm FPS ≤ 5%, SoC < 80 °C, 0 lần sập |
| LT-04 | TC-04, TC-05 | Mất LAN 24 giờ, gửi bù đúng thứ tự ≥ 99%, UPS 1000 VA nuôi Jetson, PoE và router ≥ 30 phút, phục hồi ≤ 60 giây |
| LT-05 | TC-06 | Mất nhịp báo trong ≤ 2 phút, che hoặc xoay ≤ 60 giây, mất RTSP ≤ 30 giây |
| LT-06 | TC-07, TC-08 | Kiểm 500 khung, che kín ≥ 95% khuôn mặt, không lưu định danh sinh trắc học, kiểm TLS, quyền xem và từ chối đọc DB thiếu khóa |
| LT-07 | TC-09 | 0% trùng tập, báo cáo 3–12 m theo ngưỡng chốt ở P00 |
| LT-08 | TC-10 | Thử ngược sáng và bậc thang, không báo sai vì chiếu sàn lên vùng dốc |

- [ ] Mỗi biên bản ghi mã bài, commit, mã mô hình, thiết bị, cấu hình, thời gian, số đo, ngưỡng, kết luận, người xác nhận và mã tham chiếu nội bộ. Lưu log gốc ở nơi có phân quyền. Commit `test(lab): P07 đối chiếu tám bài Lite với tiêu chí bàn giao`.

**Điểm dừng trước hiện trường.** 8/8 LT chỉ chứng minh phạm vi lab. Theo TC-11, đối chiếu riêng TC-01 đến TC-10 và điều kiện TC-12 của A. Ghi từng phần thiếu, người xử lý và phép thử bổ sung. Giữ ở lab khi còn điều kiện bắt buộc chưa đạt.

- [ ] Nhóm thiết bị đối chiếu tải TC-01 và TC-12. Nếu mới đo hai camera, chưa thể xác nhận ba camera. Khi bổ sung MP4 cho TC-02, kiểm tra đúng `event_id`, clip hoàn tất ≤ 15 giây và chạy lại LT-01, LT-03.
- [ ] Nhóm vận hành kiểm riêng TC-08 về mTLS, LUKS, phân quyền, nhật ký và cập nhật ký số. Từ chối truy cập trái vùng, bản cập nhật giả và hạ cấp. Kiểm tra lưu vết từng lần thử.
- [ ] Nhóm mô hình bổ sung đối chứng loại trừ từng thành phần và chênh lệch Recall giữa các nhóm ≤ 10 điểm phần trăm theo TC-09. Thử che khuất 30–50% theo TC-10 và ghi rõ các kịch bản ngoài phạm vi Lite.

### P08 · Thử nghiệm tắt cảnh báo theo SOP-07, Gate 3 và TC-11

**Tạo** `src/ops/shadow.py`, `tests/test_shadow.py` và `docs/mau-bao-cao-thi-diem.md`. Đầu vào là biên bản P07, lịch học và các xác nhận được lưu riêng.

- [ ] Trước khi lắp đặt, hoàn thành kiểm tra ở điểm dừng P07 và rà soát theo mục 7.1 của quy chuẩn với người phụ trách pháp lý. Xác nhận hồ sơ đánh giá tác động, thông báo, đồng thuận, phạm vi sử dụng và phê duyệt lắp đặt. Kế hoạch này không xác nhận tuân thủ.
- [ ] Viết `test_shadow_stays_silent` và `test_school_days_only`. Với 13 ngày hợp lệ cộng ngày nghỉ, bản ghi trùng hoặc ngày chạy thiếu, yêu cầu `assert not ready_for_review(days)`. Đủ 14 ngày vẫn chặn gửi nếu chưa duyệt. Chạy `python -m pytest -q tests/test_shadow.py` trước và sau khi cài `ready_for_review(days: list[DailyReport]) -> bool`.
- [ ] Kiểm tra sau khởi động lại vẫn tắt thông báo. Đối chiếu sổ sự việc mỗi ngày, báo cáo không ảnh, ghi riêng đúng, sai, chưa chắc và bỏ sót. Tính số đỏ giả chia số ngày học hợp lệ theo cụm. Phân tích 100% ca bỏ sót.
- [ ] Sau 14 ngày học, chỉ trình duyệt khi đạt ngưỡng P00. Nếu chưa đạt, tiếp tục tắt cảnh báo và ghi kế hoạch đo lại. Chỉ đổi chế độ sau phê duyệt bằng văn bản của Ban giám hiệu. Thử xác nhận trong 60 giây và chuyển người dự phòng bằng sự kiện giả. Commit `feat(ops): P08 tổng hợp ngày học và kiểm soát bật cảnh báo`.
- [ ] Đối chiếu đủ bốn điều kiện bàn giao ở mục 8 của quy chuẩn, kèm biên bản 12 TC, hồ sơ mô hình và dữ liệu, kiểm tra giấy phép, SBOM/CVE, quy trình trực ban và hồ sơ phê duyệt. Tách kết quả pilot khỏi nghiệm thu sản phẩm mở rộng.
