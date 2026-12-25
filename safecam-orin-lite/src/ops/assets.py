"""Explicit, checksum-pinned downloads. Importing this module never uses the network."""
import hashlib
import shutil
import urllib.request
from pathlib import Path

PRETRAINED = Path(__file__).resolve().parents[2] / "models" / "pretrained"
ASSETS = {
    "yolo26s-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt",
        "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646",
    ),
    "yunet_mit.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
}


def validate(path: Path, name=None):
    expected = ASSETS[name or path.name][1]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 không khớp, chặn nạp {path.name}")
    return path


def fetch():
    PRETRAINED.mkdir(exist_ok=True, parents=True)
    for name, (url, _) in ASSETS.items():
        path = PRETRAINED / name
        if not path.exists():
            part = path.with_suffix(".download")
            try:
                with urllib.request.urlopen(url, timeout=120) as response, part.open("wb") as out:
                    shutil.copyfileobj(response, out)
                validate(part, name).replace(path)
            finally:
                part.unlink(missing_ok=True)
        print("SHA-256 OK", validate(path))


if __name__ == "__main__":
    fetch()
