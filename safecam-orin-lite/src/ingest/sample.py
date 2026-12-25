"""Select one verified test video for the PC viewer."""
from pathlib import Path
from random import choice

from src.ingest.manifest import load,sha
from src.ops.lab import DATA


def choose_sample(previous=None) -> Path:
    try:
        records = load(DATA,check_files=False)
    except FileNotFoundError as exc:
        raise ValueError("Thiếu danh mục datasets/manifest.csv để chọn video mẫu.") from exc
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError("Danh mục video mẫu không hợp lệ. Hãy kiểm tra manifest.csv.") from exc

    root = DATA.resolve()
    candidates = {}
    for row in records:
        if row["split"]!="test":
            continue
        path = DATA/row["file"]
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Đường dẫn video mẫu không hợp lệ · {path.name}")
        if path.is_file():
            candidates[path] = row["sha"]
    if not candidates:
        raise ValueError("Không tìm thấy video tập kiểm tra. Hãy kiểm tra thư mục datasets.")
    if previous is not None and len(candidates)>1:
        candidates.pop(Path(previous).resolve(),None)
    selected = choice(list(candidates))
    if sha(selected)!=candidates[selected]:
        raise ValueError(f"Video mẫu đã thay đổi · {selected.name}. Hãy kiểm tra lại nguồn.")
    return selected
