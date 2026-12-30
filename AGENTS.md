# AGENTS.md — Hợp Đồng Điều Phối Multi-Agent (`neon high` vs. `helium high`)

Tài liệu này quy định phân công trách nhiệm và cổng kiểm duyệt giữa **Lead Architect (`neon high`)** và **Implementation Worker (`helium high`)** trong Monorepo `ChildWatch` (Full Config A — 1 Camera Edge trên Jetson Orin Nano 8GB Super 25W).

## 1. Quy Tắc Khởi Đầu Phiên

Trước khi thực hiện bất kỳ thao tác ghi file nào, mọi Agent phải:
1. Chạy hoặc đọc đầu ra của `.agents/scripts/session_brief.py`.
2. Đọc `GEMINI.md`, `docs/PROJECT_STATE.md` và `docs/API_CONTRACT.md`.
3. Kiểm tra đúng phạm vi file và trạng thái EPIC hiện tại trong `docs/project_manifest.json` / `docs/PROJECT_STATE.md`.

## 2. Năm Công Việc Bắt Buộc Do `neon high` Trực Tiếp Thực Hiện

Tuyệt đối **KHÔNG** ủy thác cho `helium high` các hạng mục cốt lõi sau:

1. **Khôi phục khung Monorepo, kiểm toán dữ liệu & chia tập không rò rỉ:** `dedup_audit.py` (SHA-256 + pHash/dHash, gom theo `source_stem`, đảm bảo 0% leakage giữa `train / val / locked_test`).
2. **Huấn luyện Dual-Stream & khớp ngưỡng Fusion:** `extract_pose_cache.py`, `train_2a_dyadgcn.py`, `train_2b_videomae_small.py` (kèm Hard-Negative Mining) và `train_fusion.py` (chỉ khớp ngưỡng trên `val`, chấm 1 lần duy nhất trên `locked_test` và `cross_test`).
3. **Xuất 4 file ONNX & kiểm định sai số số học:** `export_jetson_onnx.py`, `SHA256SUMS`, kiểm tra parity ONNXRuntime vs. PyTorch trên 100 mẫu thật (`< 0.01` xác suất, `< 1–2 px` tọa độ pose).
4. **Đọc log dài, đánh giá benchmark & kiểm toán E2E/đóng gói Jetson:** Tổng hợp từ `runtime/benchmark_results.json`, `runtime/onnx_parity_report.json` và chạy đóng gói runtime gọn nhẹ.
5. **Chỉnh sửa file hợp đồng lõi & đồng bộ SSOT:** `GEMINI.md`, `AGENTS.md`, `docs/API_CONTRACT.md`, `docs/project_manifest.json`, `configs/config.orin_nano_1cam.yaml`, và chạy `sync_project_state.py --stamp`.

## 3. Các Công Việc An Toàn Giao `helium high` (Dưới Kiểm Duyệt Của `neon high`)

Mỗi phiên chỉ giao **1 module hoặc 1 nhóm màn hình độc lập** với hợp đồng `docs/API_CONTRACT.md` đã khóa cứng:
- **Prompt 6 (EPIC-04b):** Backend Training Studio APIs (`backend/app/core/job_runner.py`, `backend/app/api/training.py`, `backend/tests/test_training_api.py`).
- **Prompt 7 (EPIC-05a):** Frontend Next.js khung static export + màn hình vận hành `/` và `/events`.
- **Prompt 8 (EPIC-05b):** Frontend màn hình `/training` gọn sạch.
- Unit tests cô lập và tài liệu phụ trợ theo phạm vi đã chỉ định.

## 4. Cổng Kiểm Duyệt Của `neon high` Khi Nhận Bàn Giao Từ `helium high`

Trước khi chốt mốc trong `docs/project_manifest.json`, `neon high` bắt buộc kiểm tra:
- Schema JSON và trường `snake_case` khớp 1:1 với `docs/API_CONTRACT.md`.
- Tự chạy lại lệnh kiểm thử (`pytest -v`, `npm run build`, kiểm tra từ cấm trên `/` và `/events`).
- Cập nhật `docs/project_manifest.json`, chạy `python .agents/skills/project-sync-keeper/scripts/sync_project_state.py --stamp`, xác nhận exit code `0`.
- Ghi báo cáo trung thực kèm nhãn `ĐÃ ĐO THẬT` | `MỚI CODE - CHƯA TEST` | `CHƯA KIỂM CHỨNG TRÊN JETSON`.
