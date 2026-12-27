# Training Pipeline — ChildWatch (Full Config A Dual-Stream)

Thư mục `training/` chỉ dùng trên **Máy Train/Dev** (PC Lab RTX 5090 32GB hoặc Laptop/PC GPU 8GB+ như RTX 4060). **KHÔNG** đóng gói thư mục này khi triển khai lên NVIDIA Jetson Orin Nano 8GB.

## 1. Cài Đặt PyTorch Theo Hồ Sơ Phần Cứng

Đặt biến môi trường cache về ngay thư mục dự án trên Windows để không đầy ổ `C:`:

```powershell
$env:HF_HOME = "$PWD\.cache\huggingface"
$env:TORCH_HOME = "$PWD\.cache\torch"
```

Chọn **ĐÚNG 1** hồ sơ bên dưới trước khi cài `training/requirements.txt`:

- **Hồ sơ A — PC Lab RTX 5090 (32 GB VRAM, Blackwell `sm_120`, BF16):**
  ```powershell
  pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ```
- **Hồ sơ B — Laptop/PC GPU 8 GB VRAM (VD: RTX 4060, Ada `sm_89`, FP16 + Gradient Checkpointing):**
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  ```

Sau đó cài các thư viện huấn luyện:
```powershell
pip install -r training/requirements.txt
```

## 2. Bộ 6 Dataset CCTV Sạch Chuẩn Hóa (~3,000–4,500 Clip)

Nguyên tắc: Chất lượng CCTV thật ưu tiên tuyệt đối, dedup bằng **SHA-256 + pHash/dHash**, gom theo `source_stem` bảo đảm **0% rò rỉ** giữa `train / val / locked_test`, lưu chỉ mục tại `datasets/dataset_manifest.json`.

| Mã Preset | Nguồn | Vai trò |
| :--- | :--- | :--- |
| `rwf2000` | HuggingFace: `A1mal/RWF-2000-Dataset` | 2,000 clip CCTV thật (xương sống chính). |
| `airtlab` | GitHub: `airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos` | 350 clip đùa giỡn vs đánh thật (trọng tâm Hard-Negative Mining). |
| `surv_fight` | GitHub: `sayibet/fight-detection-surv-dataset` | ~300 clip CCTV góc giám sát. |
| `rlvs_clean` | Kaggle: `mohamedmustafa/real-life-violence-situations-dataset` | Chọn lọc đời thực (nếu thiếu `%USERPROFILE%\.kaggle\kaggle.json`, script tự bỏ qua sạch). |
| `unidatapro_cross_test` | HuggingFace: `UniDataPro/fight-detection-video` | Giữ riêng 100% làm `cross_test` ngoài miền, không đưa vào Train. |
| `gmdcsa24_fall` | GitHub: `ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos` | Hiệu chuẩn Kênh F té ngã. |

## 3. Quy Trình Huấn Luyện Chuẩn (Prompt 1 → Prompt 4)

1. **Chuẩn bị dữ liệu & lọc trùng (`Prompt 1`):**
   - `python training/scripts/download_all.py`
   - `python training/scripts/dedup_audit.py`
2. **Trích Pose Cache & Nhánh 2A `DyadGCN-Lite` (`Prompt 2`):**
   - `python training/scripts/extract_pose_cache.py`
   - `python training/scripts/train_2a_dyadgcn.py`
3. **Nhánh 2B `VideoMAE-v2-Small` + Hard-Negative Mining + Fusion (`Prompt 3`):**
   - `python training/scripts/train_2b_videomae_small.py --resume`
   - `python training/scripts/train_fusion.py`
4. **Xuất 4 file ONNX (opset 17) & kiểm định parity (`Prompt 4`):**
   - `python training/scripts/export_jetson_onnx.py`
   - `python training/scripts/export_jetson_onnx.py --verify-pack`
5. **Chạy tự động nối chuỗi qua đêm (sau khi hoàn tất script ở Prompt 4):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\training\scripts\run_train_all.ps1
   ```
