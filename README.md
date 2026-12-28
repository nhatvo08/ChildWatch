# ChildWatch (SafeCam AI — Full Config A)

Hệ thống giám sát phát hiện bạo lực, bắt nạt góc khuất và té ngã theo thời gian thực cho **1 Camera chủ lực @ 12 FPS**, thiết kế cho **NVIDIA Jetson Orin Nano 8GB Super (25W)**, xử lý 100% On-Premise kèm bảo vệ quyền riêng tư **Double Face Blur** (`YuNet MIT ∪ Pose Head Box`).

## Trạng thái bản thử một camera

- [Quy trình cài Jetson, kết nối camera IP và kiểm tra ba vòng](docs/QUY_TRINH_JETSON_1CAM.md)
- [Kết quả chạy TensorRT FP16 trên GTX 1650 và các mục còn phải đo trên Jetson](docs/KIEM_THU_TENSORRT_1CAM.md)
- [Excel trình bày chức năng của giám thị, quản trị viên và ban giám hiệu](outputs/01a2bb17-b7d2-78e1-bf1b-2219f6103d3a/ChildWatch_Chuc_nang_theo_vai_tro.xlsx)

Xem [đặc tả chức năng](docs/DAC_TA_BO_SUNG_1CAM.md), [biên bản kiểm thử](docs/KIEM_THU_1CAM.md), [hợp đồng API](docs/API_CONTRACT.md) và [hướng dẫn Jetson](deploy/jetson/README.md). Bản này dành cho bàn thử. Còn báo vàng nhầm khi đùa giỡn và thiếu bằng chứng vận hành trên thiết bị.

Dùng `/` để giám sát, `/events/` để nhận và xử lý, `/accounts/` để phân quyền, `/reports/` để xem báo cáo BGH và xếp lịch. Tại `/training/` quản trị viên có thể cấu hình góc camera, quyền học và đối chiếu bản gợi ý. Mặc định dùng bộ nhận diện ban đầu. Môi trường trường học cần cấu hình HTTPS và tài khoản theo hướng dẫn triển khai.

## Kiến Trúc Cốt Lõi (Full Config A)

- **Tầng 0 (Ingest & Sức khỏe):** MediaMTX + NVDEC (`1 FPS` nghỉ ↔ `12 FPS` hoạt động), Tamper Detection `<= 60s`, Heartbeat `30s`.
- **Tầng 1 (Pose & Tracking):** `YOLO26s-pose` (`672×384`, 16:9 không letterbox) + theo dõi IoU + `DyadTube(min_id, max_id)` + chuẩn hóa `Homography / Torso-Scale` + Top-12 cặp ưu tiên `S_prio`.
- **Tầng 2 (Dual-Stream bắt buộc):**
  - Nhánh 2A: `DyadGCN-Lite` (~1.64M params, cửa sổ 3.2s).
  - Nhánh 2B: `VideoMAE-v2-Small` (`ViT-Small`, ~21.88M params, `16×224×224`, `Semaphore=1`).
  - Hợp nhất: **Occlusion-Gated Fusion** + Temperature Scaling.
- **Tầng 3 (Hậu kiểm & Cảnh báo):** `Co-Walking Veto` (1.5s, cosine similarity `>= 0.70`), 3 mức cảnh báo (`NORMAL`, `YELLOW_REVIEW`, `RED_CONFIRMED`), kênh `weapon_W: false`, không thu âm mặc định.
- **Fast-Path & Lưu trữ:** Cung cấp liên kết đến 3 ảnh mờ mặt `< 150 KB` qua `/ws/live` với mục tiêu `<= 3.0s`; nén clip MP4 6s bất đồng bộ trên tiến trình nền hạ ưu tiên CPU; hàng đợi SQLite `runtime/events_queue.db` tự xóa sau 30 ngày.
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

## Lộ Trình Thực Thi

Xem chi tiết trong `docs/MASTER_LAB_TASKS.md` và bộ Prompt chia nhỏ trong `docs/ANTIGRAVITY_HANDOFF.md`.
- **Đường chuẩn đầy đủ:** `Prompt 0` → `Prompt 1` → `Prompt 2` → `Prompt 3` → `Prompt 4` → `Prompt 5` → `Prompt 6` → `Prompt 7` → `Prompt 8` → `Prompt 9`.
- **Lối tắt lấy Demo sớm:** `Prompt 0` → `Prompt 1` → `Prompt 5` (Smoke-Test Fallback) → `Prompt 7`, sau đó hoàn thiện phần huấn luyện và triển khai.
