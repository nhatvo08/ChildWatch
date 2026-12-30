# ChildWatch (SafeCam AI — Full Config A)

Hệ thống giám sát phát hiện bạo lực, bắt nạt góc khuất và té ngã theo thời gian thực cho **1 Camera chủ lực @ 12 FPS**, thiết kế cho **NVIDIA Jetson Orin Nano 8GB Super (25W)**, xử lý 100% On-Premise kèm bảo vệ quyền riêng tư **Double Face Blur** (`YuNet MIT ∪ Pose Head Box`).

## Trạng thái bản thử một camera

- [Hướng dẫn nhận cảnh báo LAN và kết quả mô phỏng ba thiết bị](frontend/README.md#4-cảnh-báo-trong-mạng-lan)
- [Quy trình cài Jetson, kết nối camera IP và kiểm tra ba vòng](docs/QUY_TRINH_JETSON_1CAM.md)
- [Kết quả chạy TensorRT FP16 trên GTX 1650 và các mục còn phải đo trên Jetson](docs/KIEM_THU_TENSORRT_1CAM.md)
- [Excel trình bày chức năng của giám thị, quản trị viên và ban giám hiệu](outputs/01a2bb17-b7d2-78e1-bf1b-2219f6103d3a/ChildWatch_Chuc_nang_theo_vai_tro.xlsx)
- [Gói bàn thử và các bước chuẩn bị triển khai Jetson](deploy/jetson/README.md#bàn-giao-gói-thử-lan)
- [Lệnh SSH, chuyển gói và kiểm tra SHA-256 trên Jetson](docs/QUY_TRINH_JETSON_1CAM.md#2-mang-mô-hình-từ-windows-sang-jetson)

**ĐÃ ĐO THẬT trên máy phát triển (29/12/2026).** ChildWatch gửi thành công tới đầu nhận HTTPS thử trên IP Wi‑Fi của cùng máy. Ba hồ sơ Desktop Chrome, Android Pixel 7 và iPhone 15 đều mở đúng phiếu và bấm được **Đã nhận** trong mô phỏng Chromium. **CHƯA KIỂM CHỨNG TRÊN JETSON** về nhận tin trên thiết bị thật, khi khóa màn hình và độ trễ đầu cuối p95 ≤ 3 giây.

Trước khi đưa lên Jetson, dựng lại gói bàn thử trên Windows bằng `deploy/jetson/package_for_jetson.py`. Khi có Jetson, thực hiện [nghiệm thu ntfy qua LAN](frontend/README.md#5-nghiệm-thu-ntfy-trên-jetson) rồi ghi số đo theo thiết bị và trạng thái màn hình.

Xem [trạng thái dự án](docs/PROJECT_STATE.md), [hợp đồng API](docs/API_CONTRACT.md), [quy chuẩn KPI & pháp lý](docs/specs/03_YEU_CAU_BAT_BUOC_DE_DAT_KPI_THUC_TE.md) và [hướng dẫn Jetson](deploy/jetson/README.md). Bản này dành cho bàn thử. Còn báo vàng nhầm khi đùa giỡn và thiếu bằng chứng vận hành trên thiết bị.

Dùng `/` để giám sát, `/events/` để nhận và xử lý, `/accounts/` để phân quyền, `/reports/` để xem báo cáo BGH và xếp lịch. Tại `/training/` quản trị viên có thể cấu hình góc camera, quyền học và đối chiếu bản gợi ý. Mặc định dùng bộ nhận diện ban đầu. Môi trường trường học cần cấu hình HTTPS và tài khoản theo hướng dẫn triển khai.

## Kiến Trúc Cốt Lõi (Full Config A)

- **Tầng 0 (Ingest & Sức khỏe):** MediaMTX + NVDEC (điều tốc 4 nấc: `1 FPS` nghỉ ↔ `5–6 FPS` 1 người bình thường ↔ `12 FPS` hoạt động), Tamper Detection `<= 60s`, Heartbeat `30s`.
- **Tầng 1 (Pose & Tracking):** `YOLO26s-pose` (`672×384`, 16:9 không letterbox) + theo dõi IoU + `DyadTube(min_id, max_id)` + chuẩn hóa `Homography / Torso-Scale` + Top-12 cặp ưu tiên `S_prio`.
- **Tầng 2 (Dual-Stream bắt buộc):**
  - Nhánh 2A: `DyadGCN-Lite` (~1.49M params, cửa sổ 3.2s).
  - Nhánh 2B: `VideoMAE-v2-Small` (`ViT-Small`, ~21.88M params, `16×224×224`, `Semaphore=1`).
  - Hợp nhất: **Occlusion-Gated Fusion** + Temperature Scaling.
- **Tầng 3 (Hậu kiểm & Cảnh báo):** `Co-Walking Veto` (1.5s, cosine similarity `>= 0.70`), 3 mức cảnh báo (`NORMAL`, `YELLOW_REVIEW`, `RED_CONFIRMED`), kênh `weapon_W: false`, không thu âm mặc định.
- **Fast-Path & Lưu trữ:** Cung cấp liên kết đến 3 ảnh mờ mặt `< 150 KB` qua `/ws/live` với mục tiêu `<= 3.0s`; nén clip MP4 bất đồng bộ trên tiến trình nền hạ ưu tiên CPU (15 giây gồm 8 giây trước + 7 giây sau mốc bắt đầu với xô xát/dồn góc, 6 giây với loại khác); hàng đợi SQLite `runtime/events_queue.db` tự xóa sau 30 ngày.
- **Web UI & Serving:** Next.js App Router (`output: 'export'`) xuất gói tĩnh vào `frontend/out/` và được FastAPI phục vụ trực tiếp tại cổng `8000` (không cài Node.js trên Jetson).

## Cấu Trúc Monorepo

```text
ChildWatch/
├── GEMINI.md                     # Luật tối thượng cho AI
├── AGENTS.md                     # Hợp đồng điều phối neon high vs helium high
├── .agents/                      # Hooks, session_brief.py và project-sync-keeper
├── configs/                      # config.orin_nano_1cam.yaml & zones/cam1_mask.json
├── docs/                         # project_manifest.json (SSOT), PROJECT_STATE.md, API_CONTRACT.md, specs/
├── backend/                      # FastAPI runtime, AI modules, SQLite queue, tests
├── training/                     # Pipeline tải 6 bộ CCTV sạch, dedup, train 2A/2B/Fusion, export ONNX
├── frontend/                     # Next.js App Router static export (Warm Editorial Cream / Graphite)
└── deploy/jetson/                # MediaMTX, TensorRT FP16 builder, đóng gói runtime & systemd
```

## Thiết Lập Nhanh (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ./backend[dev]

# Chọn ĐÚNG 1 trong 2 hồ sơ PyTorch theo GPU:
# Hồ sơ A — PC Lab RTX 5090 (32GB, Blackwell sm_120):
#   pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/cu128
# Hồ sơ B — Laptop/PC GPU 8GB (VD: RTX 4060, Ada sm_89):
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

pip install -r training/requirements.txt
```

## Lệnh Đồng Bộ SSOT & Chạy Thử Backend

```powershell
# Đồng bộ docs/PROJECT_STATE.md từ docs/project_manifest.json và chạy audit từ cấm
python .agents/skills/project-sync-keeper/scripts/sync_project_state.py --stamp

# In tóm tắt nhanh đầu phiên
python .agents/scripts/session_brief.py

# Khởi chạy FastAPI (cổng 8000, tự mount frontend/out/ nếu đã build)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## Trạng Thái Thực Thi & Tài Liệu Tham Chiếu

Xem tiến độ chi tiết từng EPIC (`EPIC-00` → `EPIC-08`) và kiểm kê đĩa tự động trong [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md) (sinh từ nguồn chân lý [`docs/project_manifest.json`](docs/project_manifest.json)). Hướng dẫn huấn luyện nằm tại [`training/README.md`](training/README.md).
