---
name: project-sync-keeper
description: Quy trình bắt buộc đồng bộ SSOT từ docs/project_manifest.json sang docs/PROJECT_STATE.md và kiểm tra từ cấm kiến trúc trên Monorepo ChildWatch.
---

# Skill: `project-sync-keeper`

## Khi nào bắt buộc dùng

- Sau khi hoàn thành bất kỳ EPIC hoặc mốc công việc nào trong `docs/project_manifest.json`.
- Sau khi sửa đổi bất kỳ file lõi nào (`GEMINI.md`, `AGENTS.md`, `README.md`, `docs/API_CONTRACT.md`, `configs/config.orin_nano_1cam.yaml`).
- Trước khi commit Git hoặc bàn giao phiên sang Agent khác.

## Quy trình bắt buộc (3 bước)

1. **Chỉ chỉnh sửa `docs/project_manifest.json`** (tuyệt đối không sửa tay `docs/PROJECT_STATE.md`).
   - Cập nhật trạng thái EPIC (`pending` | `in_progress` | `done`), nhãn kiểm chứng (`ĐÃ ĐO THẬT` | `MỚI CODE - CHƯA TEST` | `CHƯA KIỂM CHỨNG TRÊN JETSON`), ghi chú lệnh kiểm thử thực tế.
2. **Chạy script đồng bộ & kiểm toán từ cấm:**
   ```powershell
   python .agents/skills/project-sync-keeper/scripts/sync_project_state.py --stamp
   ```
   - Script sẽ tự động:
     - Đọc `docs/project_manifest.json`.
     - Quét trạng thái thực tế trên đĩa (`docs/specs/`, `backend/`, `training/`, `frontend/out/`, `datasets/`, `models/onnx/`, `models/trt/`, `runtime/`).
     - Kiểm toán 5 từ cấm kiến trúc trên 5 file lõi (`GEMINI.md`, `AGENTS.md`, `README.md`, `docs/API_CONTRACT.md`, `configs/config.orin_nano_1cam.yaml`).
     - Sinh mới `docs/PROJECT_STATE.md`.
     - Ghi timestamp UTC vào `docs/project_manifest.json` khi truyền `--stamp`.
3. **Kiểm tra đầu ra đầu phiên:**
   ```powershell
   python .agents/scripts/session_brief.py
   ```
   - Chỉ được coi là đạt khi **cả hai lệnh trả về exit code `0`**.
