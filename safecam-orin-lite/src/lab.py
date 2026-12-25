"""Shared PC settings. Keep all model and runtime files outside version control."""
import os
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DATA = ROOT / "datasets"
RUN = ROOT / "runtime"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_CONFIG_DIR"] = str(RUN / "yolo")
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_VERBOSE"] = "false"


def config(**changes):
    with (ROOT / "configs/config.pc_lab.yaml").open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream) | changes
    allowed = dict(size=[672, 384], top_k=8, samples=48, window=3.2, stride=0.5,
                   post_observe=1.5, channels=["K", "B"], shadow_mode=True,
                   audio=False, mp4=False, video_2b=False)
    if (any(values.get(k) != v for k, v in allowed.items())
            or values["fps"] not in (10, 12) or not 14 <= values["retention_days"] <= 30):
        raise ValueError("Cấu hình không đáp ứng quy trình Lite trong phòng thử nghiệm")
    return values


def device_info():
    if not torch.cuda.is_available():
        raise RuntimeError("Cần PyTorch CUDA và GPU NVIDIA cho bản PC")
    gpu = torch.cuda.get_device_properties(0)
    probe = torch.ones((32, 32), device="cuda")
    if (probe @ probe).mean().item() != 32:
        raise RuntimeError("GPU không vượt qua kiểm tra tính toán")
    return dict(device=gpu.name, vram_mb=gpu.total_memory // 2**20,
                torch=str(torch.__version__), cuda=torch.version.cuda)


if __name__ == "__main__":
    print(device_info())
    print(config())
