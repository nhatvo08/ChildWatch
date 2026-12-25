from pathlib import Path
import cv2
import numpy as np
from src.ops.lab import config


def resize_frame(frame,size,portrait_fit):
    h,w = frame.shape[:2]
    width,height = size
    if not portrait_fit or w>=h:
        return cv2.resize(frame,size,interpolation=cv2.INTER_LINEAR)
    fit = max(1,round(w*height/h))
    left = (width-fit)//2
    scaled = cv2.resize(frame,(fit,height),interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(scaled,0,0,left,width-fit-left,
                              cv2.BORDER_CONSTANT,value=(114,114,114))


def read_video(path: Path, fps=12, *, portrait_fit=False, info=None):
    size = tuple(config(fps=fps)["size"])
    if not Path(path).is_file():
        raise ValueError("Không tìm thấy video cục bộ")
    reader = cv2.VideoCapture(str(path))
    try:
        rate = reader.get(cv2.CAP_PROP_FPS)
        if not reader.isOpened() or not 0 < rate <= 1000:
            raise ValueError("Không đọc được tốc độ khung hình")
        if info is not None:
            info["source_fps"] = float(rate)
        index, due, previous = 0, 0.0, -1
        while reader.grab():
            pts = reader.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not np.isfinite(pts) or pts <= previous:
                pts = max(index / rate, previous + 1 / rate)
            previous = pts
            index += 1
            if pts + 1e-6 < due:
                continue
            ok, frame = reader.retrieve()
            if not ok:
                raise ValueError("Khung hình bị lỗi")
            due = (int(pts * fps + 1e-6) + 1) / fps
            yield pts, resize_frame(frame,size,portrait_fit)
        if not index:
            raise ValueError("Video rỗng")
    finally:
        reader.release()
