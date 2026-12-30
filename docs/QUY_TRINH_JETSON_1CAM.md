# ChildWatch trên Jetson Orin Nano 8 GB và một camera IP

**Bản chạy TensorRT 10 | Hướng dẫn cho kỹ thuật viên tại bàn thử**

Mục tiêu đầu tiên là thấy hình đã che mặt trên trình duyệt, có phiếu khi một người vào vùng cấm và máy tự nối lại sau khi mất tín hiệu. Chỉ dùng cảnh thử được phép, ưu tiên người lớn tham gia thử. Giữ chế độ im lặng trong giai đoạn đánh giá.

**CHƯA KIỂM CHỨNG TRÊN JETSON.** Gói dành cho thử nội bộ. Dịch vụ Jetson bắt buộc nạp bốn engine TensorRT dựng ngay trên máy. Chạy đủ các tình huống ở bước 7 và đối chiếu bằng chứng từng mô hình ở bước 8 trước khi lên lịch sử dụng tại trường.

| Chặng | Làm tại | Đầu ra để đi tiếp |
|---|---|---|
| 1–2 | Máy phát triển và Jetson | Gói đúng mã băm, giải nén ở thư mục mới, có bốn mô hình và cấu hình hợp nhất |
| 3–4 | Jetson và camera | Đọc được video H.264 từ đường dẫn nội bộ cam1 |
| 5–6 | Jetson và máy trực | Đăng nhập HTTPS, hình chuyển động, đúng nguồn, có quyền theo vai trò |
| 7–8 | Nhóm nghiệm thu | Ba biên bản thử, nhật ký tải 24 giờ, kết luận rõ các mục còn thiếu |
| 9 | Kỹ thuật viên | Khoanh vùng lỗi và phục hồi có kiểm soát |

## 1. Chuẩn bị kết nối

Cắm camera vào switch PoE phù hợp hoặc cấp nguồn theo nhà sản xuất. Nối cổng mạng Jetson vào cùng mạng nội bộ với camera. Máy trực phải truy cập được HTTPS của Jetson. Chỉ cấp quyền quản trị thiết bị cho kỹ thuật viên.

| Thành phần | Ví dụ để thay bằng giá trị tại chỗ |
|---|---|
| Jetson | `192.168.1.100`, tài khoản SSH `jetson`, NVMe, nguồn và tản nhiệt phù hợp chế độ 25 W |
| Camera | `192.168.1.50`, RTSP TCP cổng 554, tài khoản chỉ xem, bật H.264, tắt âm thanh. Ưu tiên khung 16:9 và nguồn ít nhất 12 hình/giây |
| Luồng nội bộ | MediaMTX nhận luồng từ camera. ChildWatch đọc `rtsp://127.0.0.1:8554/cam1` ngay trên Jetson |
| Người dùng | Mở `https://192.168.1.100`. Kênh thông báo ở cổng 8443. Chỉ mở cho mạng được phép, giữ 8000, 8090 và 8554 ở loopback |
| Chứng thư | Chuẩn bị chứng thư máy chủ có địa chỉ IP Jetson trong SAN, khóa riêng và chứng thư gốc CA do đơn vị quản lý. Cài CA tin cậy lên Jetson và máy trực |
| Dữ liệu | Ổ chứa runtime phải mã hóa. Xác định người trực chính, dự phòng và người duyệt. Không ghi mật khẩu, khóa xác thực hoặc token vào Excel, ảnh chụp hay Git |

Các lệnh Linux dưới đây dùng Bash. Chạy từng khối, đọc đầu ra và dừng khi có lỗi. Dùng JetPack 6.2 dành cho đúng bo mạch theo [hướng dẫn NVIDIA](https://developer.nvidia.com/embedded/jetpack-sdk-62). Kiểm tra cấu hình trên Jetson.

~~~bash
uname -m
head -1 /etc/nv_tegra_release
findmnt -no SOURCE /
lsblk -o NAME,TYPE,SIZE,MOUNTPOINTS
df -h /opt
ip -br addr
sudo nvpmodel -q
grep -i 'POWER_MODEL' /etc/nvpmodel.conf
~~~

Cần thấy `aarch64` và đủ dung lượng cho mô hình, bộ nhớ đệm cùng dữ liệu 30 ngày. Chọn đúng mã chế độ 25 W theo cấu hình thực tế bằng `sudo nvpmodel -m <ID_25W>`, thay phần trong ngoặc. Khởi động lại nếu thiết bị yêu cầu và kiểm tra lại bằng `sudo nvpmodel -q`. Không mặc định mã 2 trên mọi bo. Nếu chỉ thấy chế độ khác, kiểm tra lại ảnh hệ điều hành và cấu hình nguồn trước khi đo.

## 2. Mang mô hình từ Windows sang Jetson

Bản GitHub không chứa trọng số. Dựng gói mới trên máy phát triển có đủ bốn tệp ONNX, cấu hình và thư viện giao diện vào thư mục mặc định `runtime/jetson_bundle`.

~~~powershell
Set-Location F:\ChildWatch
npm.cmd --prefix frontend run build
if ($LASTEXITCODE) { throw "Dừng tại bước dựng giao diện" }
.venv/Scripts/python.exe -B training/scripts/export_jetson_onnx.py --verify-pack
if ($LASTEXITCODE) { throw "Dừng tại bước kiểm mô hình" }
.venv/Scripts/python.exe -B deploy/jetson/package_for_jetson.py
if ($LASTEXITCODE) { throw "Dừng tại bước đóng gói" }
~~~

**Chuyển gói.** Thay địa chỉ SSH và kiểm tra dấu vân tay máy đích qua kênh quản trị trước khi chấp nhận kết nối đầu tiên.

~~~powershell
Set-Location F:\ChildWatch
$bundleDir = "runtime/jetson_bundle"
.venv/Scripts/python.exe -B deploy/jetson/package_for_jetson.py --verify --output-dir $bundleDir
if ($LASTEXITCODE) { throw "Không chuyển gói lỗi" }
$dest = (Read-Host "Nhập user@IP Jetson đã xác minh").Trim()
if ($dest -notmatch '^[a-zA-Z_][a-zA-Z0-9_-]*@(?:[0-9]{1,3}\.){3}[0-9]{1,3}$') {
    throw "Dùng dạng user@IPv4 của Jetson"
}
ssh -o StrictHostKeyChecking=ask $dest 'set -e; test $(uname -m) = aarch64; test -r /etc/nv_tegra_release; test ! -e /opt/childwatch-runtime; mkdir -p ~/cw-test-trt10'
if ($LASTEXITCODE) { throw "Kiểm tra SSH, JetPack và thư mục cài. Máy đã cài cần theo mục 9." }
Push-Location $bundleDir
try {
    Get-FileHash childwatch_jetson_runtime.tar.gz -Algorithm SHA256
    scp -o StrictHostKeyChecking=yes childwatch_jetson_runtime.tar.gz SHA256SUMS bundle_manifest.json "${dest}:cw-test-trt10/"
    if ($LASTEXITCODE) { throw "Chuyển gói chưa thành công" }
} finally {
    Pop-Location
}
ssh -o StrictHostKeyChecking=yes $dest 'cd ~/cw-test-trt10 && sha256sum -c SHA256SUMS'
if ($LASTEXITCODE) { throw "Gói trên Jetson chưa qua kiểm tra mã băm" }
ssh -o StrictHostKeyChecking=yes $dest
~~~

Với máy đã có bản chạy hoặc dữ liệu, theo mục 9 về cập nhật trong cửa sổ bảo trì.

**Trên Jetson mới, tại bàn thử.** So sánh mã băm với máy gửi và bản ghi phát hành đã xác thực. SHA256SUMS đi cùng gói chỉ kiểm tra tính toàn vẹn. Mỗi lần dựng có thể tạo mã băm khác.

~~~bash
cd ~/cw-test-trt10
sha256sum -c SHA256SUMS
tar -tzf childwatch_jetson_runtime.tar.gz | head
~~~

Chỉ tiếp tục khi có `OK` và đường dẫn trong gói nằm dưới `childwatch-runtime/`. Nếu máy đã có bản chạy, chuyển sang mục 9. Không giải nén đè lên dữ liệu cũ.

~~~bash
(
  set -e
  cd ~/cw-test-trt10
  test ! -e /opt/childwatch-runtime
  work=$(mktemp -d)
  tar -xzf childwatch_jetson_runtime.tar.gz -C "$work" --no-same-owner
  cd "$work/childwatch-runtime/models/onnx"
  sha256sum -c SHA256SUMS
  sudo mv -T "$work/childwatch-runtime" /opt/childwatch-runtime
)
~~~

Phải có năm dòng `OK` gồm pose_672x384, dyadgcn_lite, videomae_v2_small, yunet_mit và fusion_config.json. Bốn tệp mô hình có đuôi .onnx. Giữ nguyên dữ liệu mặc định. Jetson chạy giao diện tĩnh và suy luận, không cần mang tập huấn luyện hoặc cài Node.js.

## 3. Cài môi trường trên Jetson

Bộ cài cần mạng để tải phụ thuộc. Xác minh nguồn tải và phiên bản trước khi chạy với quyền quản trị. Trong mạng cách ly, chuẩn bị bộ cài và gói phụ thuộc đã kiểm tra trước. Dùng tài khoản dịch vụ mặc định `safecam` và đường dẫn mặc định vì các tệp systemd đã cố định hai giá trị này.

~~~bash
cd /opt/childwatch-runtime
sudo bash deploy/jetson/install_jetson.sh
~~~

Bộ cài tạo môi trường Python, cấu hình mẫu trong `/etc/childwatch` và bật tự khởi động dịch vụ. Bộ cài tự dựng bốn engine và chạy thử với dữ liệu đầu vào bằng 0. Bước này cần thời gian và bộ nhớ, nên đóng ứng dụng dùng GPU trước khi cài. Hoàn thành cấu hình trước khi khởi động lại máy. Nếu dừng ở bước OpenCV, sửa OpenCV hệ thống có GStreamer, rồi chạy lại bộ cài. Tránh cài bản OpenCV từ pip che khuất bản của JetPack.

~~~bash
cd /opt/childwatch-runtime
sudo apt-get install -y gstreamer1.0-tools gstreamer1.0-plugins-good gstreamer1.0-plugins-bad
for plugin in rtspsrc rtph264depay h264parse nvv4l2decoder nvvidconv appsink
do
  gst-inspect-1.0 "$plugin" >/dev/null || echo "THIEU $plugin"
done
sudo -u safecam .venv/bin/python -c 'import cv2,re; print(cv2.__file__); assert re.search(r"GStreamer:\s+YES",cv2.getBuildInformation())'
sudo -u safecam .venv/bin/python -c 'import tensorrt as trt, ctypes; print(trt.__version__); ctypes.CDLL("libcudart.so.12")'
chronyc tracking
~~~

Không được có dòng `THIEU`. Cần TensorRT 10.x, CUDA 12 và Python hệ thống của JetPack. Bộ cài dùng gói `python3-libnvinfer`. Nếu thiếu, kiểm tra kho NVIDIA đúng bản JetPack rồi cài lại. Dịch vụ mặc định `CHILDWATCH_TRT_REQUIRED=1` chạy trực tiếp bốn engine, không cần wheel ONNX Runtime hay PyTorch. Không tắt biến này để né lỗi.

~~~bash
cd /opt/childwatch-runtime
sudo -u safecam bash deploy/jetson/02_build_trt_engines.sh --check
ls -lh models/trt/*_fp16.engine
~~~

Nếu thiếu engine, sai mã băm, đổi ONNX, JetPack, TensorRT hoặc chuyển bo, dừng dịch vụ trong thời gian bảo trì và dựng lại trên chính Jetson. Không dùng engine từ Windows. Kiểm tra trả mã khác 0 nếu thiếu hoặc sai tệp.

~~~bash
cd /opt/childwatch-runtime
sudo systemctl stop safecam
sudo -u safecam bash deploy/jetson/02_build_trt_engines.sh
sudo -u safecam bash deploy/jetson/02_build_trt_engines.sh --check
sudo -u safecam .venv/bin/python -m backend.app.ai.trt_runtime
~~~

Đầu ra gồm bốn dòng có số lớp FP16 lớn hơn 0 và `probe OK`. File `models/trt/fp16.json` đối chiếu bốn engine với bốn ONNX và fusion_config.json. Chỉ dùng nguồn và engine từ máy quản trị tin cậy. Kiểm tra mã băm không thay thế chữ ký phát hành.

**Thử trước khi mở camera** bằng một clip cục bộ đã được phép, có hai người ở gần nhau liên tục trong 30 giây đầu. Thay đường dẫn thật, bảo đảm safecam đọc được tệp. Chương trình không ghi ảnh hay tạo phiếu. Giữ dịch vụ dừng trong phép thử này để tránh nạp đôi mô hình.

~~~bash
cd /opt/childwatch-runtime
sudo -u safecam .venv/bin/python -m deploy.jetson.check_fp16_clip /duong-dan/canh-thu.mp4
~~~

Phải có ba dòng round 1–3. Mỗi lượt có số lần chạy dương cho bốn mô hình và có kết quả hợp nhất. Nếu thiếu cặp người liên tục, kiểm tra clip và kết quả nhận diện. Khi cần đo engine riêng với trtexec, dùng `sudo -u safecam bash deploy/jetson/02_build_trt_engines.sh --benchmark-25w`. Nhật ký ở `runtime/jetson_trt_benchmark_25w.log`. Các bài thử độc lập không cộng vào số lượt camera thật. Với máy đã cấu hình xong, khởi động lại safecam sau bảo trì và kiểm tra bước 6.

## 4. Kết nối camera IP

1. Đặt IP ổn định cho camera và Jetson. Xác nhận đường dẫn luồng với nhà sản xuất. Ví dụ đường dẫn cuối thường gặp là `/Streaming/Channels/101`, `/cam/realmonitor?channel=1&subtype=0` hoặc `/stream1`. Chọn đúng luồng **H.264**. Chuỗi giải mã hiện tại dùng rtph264depay và h264parse.
2. **Kiểm tra phiên bản MediaMTX trước khi chạy.** Bộ cài mặc định lấy v1.9.3 nếu chưa có tệp thực thi. Theo [cấu hình chính thức v1.9.3](https://raw.githubusercontent.com/bluenviron/mediamtx/v1.9.3/mediamtx.yml), hai khóa toàn cục là `protocols` và `encryption`. Gói đã dùng đúng hai khóa này. Đối chiếu ba dòng dưới đây khi kiểm tra máy đang có bản cũ. Giữ `rtspTransport: tcp` bên trong `paths.cam1`. Nếu cài sẵn phiên bản khác, đối chiếu mẫu của chính phiên bản đó.

~~~bash
cd /opt/childwatch-runtime
/usr/local/bin/mediamtx --version
grep -E '^(protocols|encryption|rtspAddress):' deploy/jetson/mediamtx.yml
~~~

~~~yaml
protocols: [tcp]
encryption: "no"
rtspAddress: 127.0.0.1:8554
~~~

3. Dùng `sudoedit /etc/childwatch/childwatch.env`. Thay giá trị trên các dòng có sẵn, tránh khai báo trùng. Chỉ đặt đường dẫn chứa tài khoản camera ở MTX_PATHS_CAM1_SOURCE. Mã hóa ký tự đặc biệt trong phần tên và mật khẩu theo quy tắc URL. Không chạy tệp env như một shell script.

~~~ini
MTX_PATHS_CAM1_SOURCE=rtsp://TEN_CHI_XEM:MAT_KHAU_DA_MA_HOA_URL@192.168.1.50:554/stream1
CHILDWATCH_AUTOSTART_CAMERA=true
CHILDWATCH_AUTOSTART_SOURCE_TYPE=rtsp
CHILDWATCH_AUTOSTART_SOURCE_URI=rtsp://127.0.0.1:8554/cam1
CHILDWATCH_JETSON_NVDEC=true
CHILDWATCH_TAMPER_ALERT_SEC=60
CHILDWATCH_SCHOOL_MODE=1
CHILDWATCH_REQUIRE_AUTH=1
CHILDWATCH_SECURE_COOKIE=1
CHILDWATCH_PUBLIC_URL=https://192.168.1.100
~~~

4. Chỉ khởi động cầu nối hình. Nguồn mở theo yêu cầu, nên trạng thái dịch vụ đang chạy chưa chứng minh đã đọc được camera.

~~~bash
sudo chown root:safecam /etc/childwatch/childwatch.env
sudo chmod 640 /etc/childwatch/childwatch.env
sudo systemctl restart mediamtx
sudo systemctl is-active mediamtx
timeout 20s ffprobe -v error -rtsp_transport tcp -select_streams v:0 -show_entries stream=codec_name,width,height,avg_frame_rate -of default=nw=1 rtsp://127.0.0.1:8554/cam1
~~~

**Đầu ra cần thấy** là `active`, `codec_name=h264` và chiều rộng, chiều cao hợp lệ. Nếu không có hình, xử lý ngay tại mục 9. Không đổi địa chỉ đọc nội bộ thành IP camera trong giao diện.

## 5. Bảo vệ truy cập và tạo tài khoản

**Chứng thư.** Ví dụ dưới giả định bộ phận quản trị đã cấp ba tệp trong thư mục riêng `~/cw-certs` trên Jetson. server.crt gồm chứng thư máy chủ và chuỗi trung gian nếu có. school-root.crt là chứng thư công khai của CA tin cậy đã được xác minh. Không đưa khóa riêng của CA lên thiết bị.

~~~bash
cd /opt/childwatch-runtime
openssl x509 -in ~/cw-certs/server.crt -noout -dates -ext subjectAltName
sudo install -m 600 ~/cw-certs/server.key /etc/childwatch/server.key
sudo install -m 644 ~/cw-certs/server.crt /etc/childwatch/server.crt
sudo install -m 644 ~/cw-certs/school-root.crt /usr/local/share/ca-certificates/childwatch-school.crt
sudo update-ca-certificates
sudo install -m 644 deploy/jetson/nginx-childwatch.conf /etc/nginx/conf.d/childwatch.conf
sudo nginx -t && sudo systemctl enable --now nginx && sudo systemctl reload nginx
~~~

Kiểm tra tên IP trong SAN và ngày hết hạn. Xóa bản sao dư của khóa riêng theo quy trình bảo mật của đơn vị. Cài CA trên máy trực và thiết bị nhận tin. Chặn cổng không dùng, kể cả trang mặc định HTTP cổng 80 nếu có. Không bỏ qua lỗi chứng thư.

**Kênh tin nhắn.** Sửa `sudoedit /etc/childwatch/ntfy-server.yml`. Đặt `base-url: "https://192.168.1.100:8443"`, giữ `auth-default-access: "deny-all"` và địa chỉ nghe `127.0.0.1:8090`. Xem [phân quyền ntfy](https://docs.ntfy.sh/config/) và [tùy chọn cấu hình của v2.11.0](https://raw.githubusercontent.com/binwiederhier/ntfy/v2.11.0/cmd/user.go). Ví dụ cho hệ thống mới, nhập mật khẩu riêng khi được hỏi. Chỉ xem đầu ra tạo token ở phiên quản trị riêng tư.

~~~bash
(
  set -e
  cw_ntfy() {
    sudo -u safecam env NTFY_CONFIG_FILE=/etc/childwatch/ntfy-server.yml /usr/local/bin/ntfy "$@"
  }
  cw_ntfy user add publisher
  for topic in desk tech board teacher1 teacher2
  do
    cw_ntfy access publisher "$topic" write-only
    cw_ntfy user add "read_$topic"
    cw_ntfy access "read_$topic" "$topic" read-only
  done
  cw_ntfy access
  cw_ntfy token add publisher
)
~~~

Kiểm tra đủ từng quyền trước khi dùng. Mỗi người đăng ký đúng kênh với tài khoản chỉ đọc của mình, ví dụ read_teacher1 đọc teacher1. Cấp tài khoản riêng cho từng người bổ sung. Chỉ ứng dụng giữ token của publisher. Tài khoản đọc ntfy và tài khoản đăng nhập ChildWatch được quản lý riêng.

**Khởi tạo admin.** Mở `sudoedit /etc/childwatch/childwatch.env`. Dùng trình quản lý bí mật để sinh mật khẩu ngẫu nhiên từ 12 ký tự trở lên cho `CHILDWATCH_ADMIN_PASSWORD` và khóa Base32 ngẫu nhiên 32 ký tự cho `CHILDWATCH_ADMIN_TOTP`. Đăng ký khóa vào ứng dụng xác thực của người phụ trách, mã 6 số đổi mỗi 30 giây. Điền token vừa tạo cho `CHILDWATCH_NTFY_TOKEN`. Không để giá trị mẫu hoặc dòng trùng.

~~~ini
CHILDWATCH_NTFY_URL=https://192.168.1.100:8443/desk
CHILDWATCH_NTFY_TECH_URL=https://192.168.1.100:8443/tech
CHILDWATCH_NTFY_BOARD_URL=https://192.168.1.100:8443/board
CHILDWATCH_NTFY_USER_teacher1=https://192.168.1.100:8443/teacher1
CHILDWATCH_NTFY_USER_teacher2=https://192.168.1.100:8443/teacher2
~~~

Dùng IP riêng bằng số cho các URL. Kênh desk dùng khi không có ca. Hậu tố sau USER_ phải khớp chính xác tên đăng nhập giám thị trực chính và dự phòng. Thiếu kênh cá nhân có thể làm gửi thất bại khi có ca. Thử trên thiết bị nhận thật bằng tin văn bản thử không chứa dữ liệu cá nhân, kiểm tra người ngoài kênh bị từ chối. Không dùng tài khoản gửi để đọc tin.

## 6. Mở hệ thống lần đầu

~~~bash
cd /opt/childwatch-runtime
read -r -p 'IPv4 LAN của Jetson trong chứng thư: ' jetson_ip
(
  set -euo pipefail
  python3 -c 'import ipaddress,sys; ipaddress.IPv4Address(sys.argv[1])' "$jetson_ip"
  sudo systemctl restart ntfy mediamtx safecam
  for unit in nginx ntfy mediamtx safecam
  do
    sudo systemctl is-active "$unit"
  done
  curl -fsS --max-time 10 "https://${jetson_ip}:8443/v1/health"
  curl -fsS --max-time 10 "https://${jetson_ip}/health" | python3 -m json.tool
)
~~~

Lần đầu nạp mô hình có thể lâu. Kiểm tra lại sau khi có hình liên tục và đồng hồ đã đồng bộ ít nhất 30 giây. Quan sát kết quả qua hai lần đọc cách nhau vài giây.

| Kiểm tra | Kết quả cần thấy |
|---|---|
| Bốn dịch vụ | Mỗi dịch vụ hiện active. Cả hai yêu cầu HTTPS thành công, không cần bỏ kiểm tra TLS |
| Đăng nhập | `auth_mode=accounts`, `shadow_mode=true`. Nếu sai, dừng thử với người thật |
| Hình trực tiếp | `camera_ok=true`, `nvdec_active=true`, `last_frame_utc` tiến lên và cách hiện tại dưới 5 giây |
| Thời gian | `clock_offset_ms` có giá trị, trị tuyệt đối tối đa 100 ms |
| Suy luận | `pipeline_mode=dual_stream_onnx`, `yunet_ready=true`, bốn mục models đều có onnx=true |
| Tăng tốc | `session_providers` của pose, dyad, video và yunet đều là `["TensorRT"]`. `ort_providers` trống là bình thường. Xem bước 8 để kiểm tra các lượt chạy |

1. Đăng nhập `https://192.168.1.100` bằng admin, mật khẩu và mã xác thực. Phải thấy hình đã che mặt trong **Giám sát**. Nếu còn lộ mặt trên luồng mặc định, dừng thử, kiểm tra YuNet và điều kiện ánh sáng.
2. Khi đã đăng nhập thành công, xóa riêng hai dòng khởi tạo ADMIN_PASSWORD và ADMIN_TOTP trong tệp env. Giữ khóa xác thực an toàn trong ứng dụng của người phụ trách. Chạy `sudo systemctl restart safecam mediamtx` và đăng nhập lại. Hai biến khởi tạo chỉ được dùng khi kho tài khoản trống.
3. Vào **Tài khoản**. Tạo tài khoản cá nhân theo vai trò, cấp quyền camera theo nhiệm vụ, mặc định tắt xem riêng. Vào **Báo cáo** để đặt ca của teacher1 và teacher2. Kiểm tra ca và kênh nhận khớp nhau.
4. Vào **Huấn luyện / Thiết lập camera / Khu vực**. Lấy ảnh nền, chọn vùng cấm, đặt tên “Cửa kho” và vẽ đa giác lồi trên sàn. Tránh chồng lên vùng loại trừ. Nếu cần hiệu chuẩn, đánh dấu bốn góc từ trái trên theo chiều kim đồng hồ, nhập chiều rộng và sâu theo mét. Xem trước, dừng camera, lưu rồi mở lại. Kiểm tra hình và vị trí sau khi khởi động lại. Nếu chuyển góc máy, dừng camera, dùng **Đổi góc camera** rồi thiết lập lại.
5. Giữ mô hình gốc. Dùng **Dạy camera** khi có căn cứ cho phép học và người duyệt. Xem lại mẫu bình thường, đánh dấu báo nhầm hoặc xác nhận đúng sự cố. Không cần hoàn thành giai đoạn học để xem hình và thử vùng cấm.

**Thử nhận tin trên điện thoại hoặc máy trực.** Trong ứng dụng ntfy, thêm máy chủ `https://192.168.1.100:8443`, đăng nhập bằng read_teacher1 và đăng ký chủ đề teacher1. Dùng kênh thử trước khi giao tài khoản. Trên Jetson chạy lệnh sau, nhập mật khẩu của publisher khi được hỏi. Lệnh thứ hai kiểm tra tài khoản đọc bị từ chối ở kênh của người khác.

~~~bash
curl --fail --user publisher --data 'ChildWatch - tin thu kenh truc 1' "https://${jetson_ip:?nhap IPv4 tu buoc khoi dong}:8443/teacher1"
curl --user read_teacher1 -sS -o /dev/null -w '%{http_code}\n' "https://${jetson_ip:?nhap IPv4 tu buoc khoi dong}:8443/teacher2/json?poll=1"
~~~

Thiết bị trực 1 phải nhận đúng một tin, thiết bị trực 2 không nhận tin đó. Lệnh thứ hai cần trả 403 với mật khẩu hợp lệ. Nếu gặp 401, xác minh lại tài khoản trước khi kết luận về phân quyền. Thử lại từng kênh với người phụ trách. Phép thử này chỉ xác minh đường truyền và phân quyền ntfy. Để đánh giá token của ứng dụng, kiểm tra thêm tin kỹ thuật do ChildWatch tạo ở bước 7.

## 7. Kiểm thử chức năng ba vòng

Dùng người lớn tình nguyện cho bài thử vùng. Dùng nguồn H.264 thử được phép, có mốc thời gian đã biết cho bài thử xô xát. Không tổ chức xô xát thật. Mỗi vòng chạy lại toàn bộ bảng. Vòng 1 khi máy đã ổn định, vòng 2 sau khi khởi động lại Jetson, vòng 3 sau ngắt và khôi phục camera. Ghi riêng lỗi, cách sửa và chạy lại đủ ba vòng sau thay đổi.

| Bài thử | Thao tác | Đầu ra đạt |
|---|---|---|
| Nguồn | So sánh đồng hồ, di chuyển trước camera, vào bằng hai trình duyệt | Hình cập nhật, đã che, cùng một nguồn. Không phát tiếng |
| Vùng cấm | Một người vào, thêm người, cùng ra hết 2 giây rồi vào lại | Có phiếu ngay từ người đầu. Phiếu không lặp khi còn người, số người thay đổi. Lượt vào lại tạo phiếu mới. Vùng không tự thành xô xát |
| Video | Cho nguồn chạy đủ trước và sau tình huống. Ví dụ mốc bắt đầu mà hệ thống ghi nhận là 09:15:20 | Phiếu có trước khi hoàn tất clip. Khi đủ dữ liệu, MP4 từ 09:15:12 đến 09:15:27, sự việc bắt đầu ở giây thứ 8. Ba ảnh và clip đều che mặt. Không có luồng âm thanh |
| Mất tín hiệu | Ngắt đường truyền trong lúc lưu clip, giữ trên 60 giây rồi nối lại | Đánh dấu thiếu hình nếu thiếu đoạn, không dùng clip thiếu để học. Kiểm tra phiếu kỹ thuật, kênh tech và tự nối lại. Mất hình không được tính là người đã ra hết |
| Quyền | Giám thị nhận và xử lý phiếu. BGH xem báo cáo. Admin được cấp xem riêng nhập lý do, mật khẩu và mã mới | BGH không sửa phiếu. Chỉ phiên được phép thấy hình rõ. Ẩn thẻ, ngắt kết nối hoặc hết 5 phút phải che lại. Không có video gốc để tải |
| Phản hồi | Thử “Báo nhầm”, “Chưa chắc” và xác nhận đúng trên các phiếu thử khác nhau | Lịch sử giữ đúng người xử lý và kết quả. Phiếu chưa chắc còn cần duyệt. Không tự thay mô hình sau một lần gắn nhãn |
| Thông báo | Kiểm tra quyền đọc từng kênh, thử gửi tin kỹ thuật và tin thử riêng cho người trực | Tin đúng người, chỉ văn bản. Khi im lặng, không đòi hỏi thông báo đỏ thật. Đánh dấu chuyển dự phòng là chưa thử nếu chưa đủ điều kiện bật thật |

Đối chiếu thời lượng trên **bản đã che** tại máy được phép. Thay tên tệp bằng đường dẫn thật của phiếu, không đưa clip ra khỏi môi trường kiểm soát.

~~~bash
ffprobe -v error -show_entries stream=codec_type,codec_name:format=duration -of json /duong-dan/clip-da-che.mp4
~~~

Đọc duration xấp xỉ 15 giây và chỉ có video. Phát lại, đối chiếu đồng hồ hoặc mốc hình của nguồn với thời điểm bắt đầu. Chỉ đo độ dài tệp chưa xác nhận được tỷ lệ 8 và 7. Nếu mô hình nhận sai thời điểm, ghi riêng sai lệch so với cảnh thật.

## 8. Đo trên thiết bị và quyết định bàn giao

Chạy trên Jetson ở mỗi vòng. Chọn số vòng 1, 2 hoặc 3. Giữ nhật ký trên ổ mã hóa, giới hạn người đọc và lọc thông tin nhạy cảm trước khi chia sẻ.

~~~bash
cd /opt/childwatch-runtime
round=1
umask 077
logdir=$(mktemp -d "$HOME/cw-check-$round-XXXXXX")
echo "$logdir"
sudo nvpmodel -q > "$logdir/power.txt"
chronyc tracking > "$logdir/clock.txt"
curl -fsS https://192.168.1.100/health > "$logdir/health.json"
sudo bash deploy/jetson/verify_jetson_live.sh > "$logdir/verify.log" 2>&1
result=$?
tail -20 "$logdir/verify.log"
echo "Exit $result"
~~~

**Đọc bằng chứng FP16.** Trên luồng camera thử đã được phép, cho hai người lớn đi gần nhau đủ lâu để theo dõi cùng cặp qua tối thiểu 16 khung hình. Mỗi lần khởi động lại dịch vụ đều phải thử lại. Đọc `/health` trước và sau tình huống để kiểm tra bộ đếm tăng. Nếu camera chỉ thấy phòng trống, hai nhánh phân tích cặp người có thể chưa chạy.

- `trt_execution` có bốn mục pose_672x384, dyadgcn_lite, videomae_v2_small và yunet_mit. Mỗi mục cần `fp16_layers > 0`, `successful_runs > 0`, `errors = 0`. Mã `engine_sha256` phải khớp tệp đang cài. Dữ liệu giả lúc khởi động không được tính.
- `verified_trt_fp16` phải có đủ bốn tên. [Cổng nghiệm thu](../deploy/jetson/gate.py) chặn khi bằng chứng thiếu hoặc lỗi. Nếu lỗi thực thi, xem nhật ký, khắc phục nguyên nhân, khởi động lại và thử lại cả ba vòng.
- Bộ đếm lớp dùng [TensorRT Engine Inspector](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1030/api/python_api/infer/Core/EngineInspector.html) để kiểm tra đầu vào và đầu ra FP16 của lớp tính toán trong engine đã chạy. Có thể có lớp FP32 và phép tích lũy FP32. Không suy ra mọi phép tính đều dùng 16 bit. Phải đối chiếu độ chính xác, mức che mặt và hiệu năng trên nguồn thật riêng.

**Đo ổn định 24 giờ.** Chạy trong phiên terminal bền vững, có người giám sát và đủ dung lượng. Ghi nhận riêng khoảng nghỉ và lúc có chuyển động. Kết thúc tự động sau 24 giờ bằng timeout thường trả 124. Kiểm tra số dòng và khoảng thời gian thực.

~~~bash
umask 077
date -Is
sudo timeout 24h tegrastats --interval 1000 > "$logdir/tegrastats.log"
date -Is
wc -l "$logdir/tegrastats.log"
sudo systemctl show safecam -p NRestarts -p ActiveState
~~~

Đối chiếu mức 25 W, RAM dưới 5,5 GB, nhiệt độ dưới 80 °C, mục tiêu 12 hình/giây khi hoạt động. So sánh thời điểm người bước vào vùng trên nguồn với lúc bàn trực hiện phiếu. Mục tiêu ít nhất 95% số lần dưới 1 giây. Ghi cả số mẫu và trường hợp chậm nhất. Đo riêng thời gian gửi thông báo, mục tiêu trong 3 giây khi được phép gửi. Theo dõi lúc vừa lưu hai clip vừa mở xem riêng. Đánh dấu chưa đo nếu thiếu bằng chứng.

| Vòng | Hình và tự nối | Vùng, độ trễ | Clip 8 + 7 | Quyền, kênh tin | Mã thoát, tải và lỗi | Người thử, thời gian, kết luận |
|---|---|---|---|---|---|---|
| 1. Ổn định | | | | | | |
| 2. Khởi động lại | | | | | | |
| 3. Phục hồi nguồn | | | | | | |

**Điều kiện tách biệt sau thử máy**

- Trước khi dùng tại trường cần có hồ sơ quyền sử dụng dữ liệu, kiểm tra giấy phép trọng số, gói phát hành đã ký và kết quả nghiệm thu phần cứng đạt. Trình giám sát chỉ hỗ trợ người trực. Không dùng cảnh báo tự động làm kết luận xử lý học sinh.
- Bản học bổ sung cần đủ mẫu hợp lệ và đối chiếu ít nhất 7 ngày đủ dữ liệu, mỗi ngày tối thiểu 1 giờ. Chỉ duyệt nếu có cải thiện và không tăng bỏ sót. Có thể tiếp tục dùng bản mặc định.
- Để xét bật cảnh báo thật, cần theo dõi im lặng tại trường 14 ngày hợp lệ, mỗi ngày tối thiểu 1 giờ, xác nhận theo dõi, tối đa 8 báo đỏ nhầm, không còn mục chưa xử lý hoặc bỏ sót theo tiêu chí hệ thống. Admin kiểm tra kết quả và phê duyệt. Sau khi được phép, thử có kiểm soát việc chuyển người dự phòng khi quá 60 giây chưa nhận và không gửi bù phiếu đã nhận.
- Ba vòng kiểm tra nhanh và bài đo 24 giờ không thay thế hai mốc theo dõi trên. Đính kèm biên bản, lỗi còn mở, người chịu trách nhiệm và quyết định trước khi bàn giao.

## 9. Xử lý sự cố và phục hồi

Chỉ xem nhật ký trên máy quản trị. Một số thông báo lỗi có thể chứa địa chỉ nguồn. Che bí mật trước khi trích dẫn.

~~~bash
sudo systemctl --failed
sudo journalctl -u mediamtx -u ntfy -u safecam -u nginx -n 80 --no-pager
sudo ss -lntp
df -h /opt
chronyc tracking
~~~

| Dấu hiệu | Kiểm tra theo thứ tự |
|---|---|
| MediaMTX báo unknown field | Kiểm tra phiên bản, hai khóa toàn cục ở bước 4 và thụt dòng YAML. Khởi động lại mediamtx sau sửa |
| ffprobe hết giờ hoặc lỗi 401 | Kiểm tra nguồn, dây, IP, cổng, quyền RTSP, đường dẫn và ký tự đặc biệt trong mật khẩu. Thử lại qua cam1 |
| Có H.264 nhưng không có hình trên web | Kiểm tra plugin ở bước 3, OpenCV, NVDEC và log safecam. Nếu HTTPS báo 502, kiểm tra trực tiếp `curl -fsS http://127.0.0.1:8000/health` |
| Lỗi chứng thư, mã xác thực hoặc xem riêng | Kiểm tra thời gian, SAN, CA, quyền camera và xem riêng. Dùng mã mới. Kiểm tra chuyển tiếp HTTPS, Host và WebSocket của nginx |
| Tin không đến | Xác minh chế độ im lặng, ca đang trực, IP riêng, CA, token gửi, quyền đọc và đúng tên kênh. Kiểm tra thiết bị nhận khi khóa màn hình |
| Clip ngắn hoặc phát chậm | Kiểm tra mất khung, đệm trước mốc, ít nhất 7 giây sau mốc, dung lượng và `ffmpeg -encoders` có libx264. Dùng mã hóa phần mềm trên bo này |
| Có engine nhưng kiểm tra vẫn lỗi | Đọc từng dòng BLOCKED. Kiểm tra thư viện JetPack, fp16.json và số lượt thực thi từng nhánh. Xem giới hạn FP16 tại bước 8 |
| Vùng báo sai sau khi di chuyển máy | Dừng camera, ghi nhận đổi góc, thiết lập vùng lại, kiểm tra bằng cách đi qua ranh giới. Không lấy cảnh cũ làm nền của góc mới |

**Cập nhật thiết bị đã có dữ liệu.** Hẹn thời gian bảo trì và bố trí người trực thay thế. Dừng ghi trước khi sao lưu nhất quán cơ sở dữ liệu, clip, cấu hình và bản chạy vào kho mã hóa. Kiểm tra khả năng phục hồi bản sao. Đặt archive, release.json và release.sig cùng thư mục. Dùng công cụ tin cậy của bản đang chạy, khóa công khai và số phiên bản đã quản lý theo [quy trình phát hành](../deploy/jetson/README.md).

~~~bash
cd /opt/childwatch-runtime
python3 deploy/jetson/stage_release.py /duong-dan/ban-da-ky /duong-dan/dich-chua-ton-tai
~~~

Công cụ chỉ xác minh và giải nén. Chỉ chuyển bản trong cửa sổ bảo trì sau khi kiểm tra thành công, cập nhật phiên bản theo quy trình và thử lại các bước 6–8. Khi cần quay lui, dùng bản đã ký cho phép quay lui từ đúng phiên bản hiện tại với `--rollback`. Bảo toàn dữ liệu mới riêng và khôi phục cơ sở dữ liệu tương ứng với bản cũ vì có loại phiếu mới. Nếu chưa khôi phục được, giữ hệ thống ngừng phát cảnh báo thật và thông báo người phụ trách.
