"""YuNet 2023 BGR preprocessing and three stride heads, matching OpenCV FaceDetectorYN."""
import cv2
import numpy as np

from .trt_pack import YUNET_OUTPUTS


class YuNet:
    def __init__(self, session, threshold, nms):
        self.session = session
        self.threshold = threshold
        self.nms = nms
        self._blob = np.zeros((1, 3, 640, 640), np.float32)
        self._last_hw: tuple[int, int] = (0, 0)

    def detect(self, frame):
        # Preserve aspect ratio. YuNet expects unscaled BGR, with padding on bottom/right.
        h, w = frame.shape[:2]
        ratio = min(640 / w, 640 / h, 1.0)
        width, height = max(1, round(w * ratio)), max(1, round(h * ratio))
        if (height, width) != self._last_hw:
            self._blob.fill(0.0)
            self._last_hw = (height, width)
        image = frame if ratio == 1 else cv2.resize(frame, (width, height))
        self._blob[0, :, :height, :width] = image.transpose(2, 0, 1)
        names = sorted(YUNET_OUTPUTS)
        result = dict(zip(names, self.session.run(names, {"input": self._blob}), strict=True))
        boxes, scores = [], []
        for stride in (8, 16, 32):
            size = 640 // stride
            cls, obj, bbox, kps = (result[f"{key}_{stride}"] for key in ("cls", "obj", "bbox", "kps"))
            for a, channels in zip((cls, obj, bbox, kps), (1, 1, 4, 10)):
                if a.shape != (1, size * size, channels) or not np.isfinite(a).all():
                    raise ValueError("Invalid YuNet output")
            conf = np.sqrt(cls.clip(0, 1) * obj.clip(0, 1)).ravel()
            idx = np.flatnonzero(conf >= self.threshold)
            if not idx.size:
                continue
            xy = (np.stack((idx % size, idx // size), axis=1) + bbox[0, idx, :2]) * stride
            with np.errstate(over="raise"):
                wh = np.exp(bbox[0, idx, 2:]) * stride
            if np.any(wh <= 0):
                raise ValueError("Invalid YuNet face extent")
            corners = xy - wh / 2
            valid = ((corners < (width, height)) & (corners + wh > 0)).all(axis=1)
            boxes.extend(np.hstack((corners, wh))[valid].tolist())
            scores.extend(conf[idx[valid]].tolist())
        if not boxes:
            return []
        # FaceDetectorYN uses Rect2i for suppression but retains float coordinates.
        rects = np.asarray(boxes).astype(np.int32).tolist()
        keep = cv2.dnn.NMSBoxes(rects, scores, self.threshold, self.nms, top_k=500)
        scale = np.array([w / width, h / height] * 2)
        return [(boxes[i] * scale).tolist() for i in np.asarray(keep).reshape(-1)]
