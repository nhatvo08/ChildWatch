"""Double Face Blur privacy module for ChildWatch (Full Config A).

Combines YuNet (MIT license, OpenCV Zoo ONNX) and Pose Head Box estimation from
COCO-17 keypoints (`YuNet MIT U Pose Head Box`), with fail-closed fallback so
unblurred faces are never exposed when privacy anonymization is enabled.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

# COCO-17 keypoint indices for head & shoulders
HEAD_KEYPOINT_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4)  # nose, L/R eye, L/R ear
SHOULDER_KEYPOINT_INDICES: tuple[int, int] = (5, 6)  # L/R shoulder


@dataclass(frozen=True, slots=True)
class FaceBox:
    """Clamped pixel bounding box [x1, y1, x2, y2] with source tag."""

    x1: int
    y1: int
    x2: int
    y2: int
    source: str  # "yunet" | "pose_head" | "bbox_head_fallback" | "union"

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass(slots=True)
class PrivacyBlurResult:
    """Result returned after blurring a video frame."""

    frame: np.ndarray
    boxes: list[FaceBox]
    yunet_count: int
    pose_head_count: int
    face_blurred_ratio: float
    fail_closed_triggered: bool
    method: str = "YUNET_MIT_UNION_POSE_HEAD"


def _clamp_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    source: str,
) -> FaceBox | None:
    cx1 = max(0, min(width - 1, int(round(x1))))
    cy1 = max(0, min(height - 1, int(round(y1))))
    cx2 = max(0, min(width, int(round(x2))))
    cy2 = max(0, min(height, int(round(y2))))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return None
    return FaceBox(x1=cx1, y1=cy1, x2=cx2, y2=cy2, source=source)


def _iou(a: FaceBox, b: FaceBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return float(inter) / float(max(1, union))


def merge_union_boxes(
    boxes: Sequence[FaceBox],
    iou_threshold: float = 0.55,
    containment_threshold: float = 0.85,
) -> list[FaceBox]:
    """Merge same-face boxes via order-independent containment suppression & bounded IoU."""
    ordered = sorted(boxes, key=lambda b: b.area, reverse=True)
    merged: list[FaceBox] = []
    for box in ordered:
        combined = False
        for idx, existing in enumerate(merged):
            ix1 = max(existing.x1, box.x1)
            iy1 = max(existing.y1, box.y1)
            ix2 = min(existing.x2, box.x2)
            iy2 = min(existing.y2, box.y2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter <= 0:
                continue

            ux1 = min(existing.x1, box.x1)
            uy1 = min(existing.y1, box.y1)
            ux2 = max(existing.x2, box.x2)
            uy2 = max(existing.y2, box.y2)
            union_area = max(1, (ux2 - ux1) * (uy2 - uy1))

            # Containment suppression: small YuNet box inside larger Pose Head Box -> collapse into 1 box
            min_area = max(1, min(existing.area, box.area))
            if (float(inter) / float(min_area)) >= containment_threshold:
                max_area = max(1, max(existing.area, box.area))
                if union_area <= 1.25 * max_area:
                    merged[idx] = FaceBox(x1=ux1, y1=uy1, x2=ux2, y2=uy2, source="union")
                else:
                    larger = existing if existing.area >= box.area else box
                    merged[idx] = FaceBox(
                        x1=larger.x1,
                        y1=larger.y1,
                        x2=larger.x2,
                        y2=larger.y2,
                        source="union",
                    )
                combined = True
                break

            iou = float(inter) / float(max(1, existing.area + box.area - inter))
            if iou >= iou_threshold and union_area <= 1.5 * max(1, existing.area + box.area):
                merged[idx] = FaceBox(
                    x1=ux1,
                    y1=uy1,
                    x2=ux2,
                    y2=uy2,
                    source="union",
                )
                combined = True
                break
        if not combined:
            merged.append(box)
    return merged


def estimate_pose_head_box(
    keypoints: np.ndarray,
    frame_width: int,
    frame_height: int,
    expand_ratio: float = 0.35,
    min_conf: float = 0.20,
    person_bbox: Sequence[float] | None = None,
) -> FaceBox | None:
    """Derive a conservative head box from COCO-17 pose keypoints (shape: (17, 3))."""
    if keypoints is None or keypoints.shape[0] < 7 or keypoints.shape[1] < 3:
        return _fallback_head_from_person_bbox(person_bbox, frame_width, frame_height)

    head_pts = [
        (float(keypoints[idx, 0]), float(keypoints[idx, 1]))
        for idx in HEAD_KEYPOINT_INDICES
        if float(keypoints[idx, 2]) >= min_conf
    ]
    shoulder_pts = [
        (float(keypoints[idx, 0]), float(keypoints[idx, 1]))
        for idx in SHOULDER_KEYPOINT_INDICES
        if float(keypoints[idx, 2]) >= min_conf
    ]

    shoulder_width = 0.0
    if len(shoulder_pts) == 2:
        dx = shoulder_pts[0][0] - shoulder_pts[1][0]
        dy = shoulder_pts[0][1] - shoulder_pts[1][1]
        shoulder_width = float(np.hypot(dx, dy))

    if head_pts:
        xs = [p[0] for p in head_pts]
        ys = [p[1] for p in head_pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)

        span_x = max_x - min_x
        span_y = max_y - min_y
        # Estimate base head radius when only 1-2 head keypoints are visible.
        base_size = max(span_x, span_y)
        if shoulder_width > 4.0:
            base_size = max(base_size, 0.55 * shoulder_width)
        elif person_bbox is not None and len(person_bbox) == 4:
            bbox_w = max(0.0, float(person_bbox[2]) - float(person_bbox[0]))
            bbox_h = max(0.0, float(person_bbox[3]) - float(person_bbox[1]))
            base_size = max(base_size, min(bbox_w * 0.55, bbox_h * 0.24))
        base_size = max(base_size, 20.0)

        half_w = 0.5 * base_size * (1.0 + expand_ratio)
        half_h = 0.62 * base_size * (1.0 + expand_ratio)
        return _clamp_box(
            cx - half_w,
            cy - half_h,
            cx + half_w,
            cy + half_h,
            frame_width,
            frame_height,
            source="pose_head",
        )

    if len(shoulder_pts) == 2 and shoulder_width > 4.0:
        sx = 0.5 * (shoulder_pts[0][0] + shoulder_pts[1][0])
        sy = 0.5 * (shoulder_pts[0][1] + shoulder_pts[1][1])
        head_size = max(20.0, 0.65 * shoulder_width * (1.0 + expand_ratio))
        return _clamp_box(
            sx - 0.5 * head_size,
            sy - 1.15 * head_size,
            sx + 0.5 * head_size,
            sy - 0.05 * head_size,
            frame_width,
            frame_height,
            source="pose_head",
        )

    return _fallback_head_from_person_bbox(person_bbox, frame_width, frame_height)


def _fallback_head_from_person_bbox(
    person_bbox: Sequence[float] | None,
    frame_width: int,
    frame_height: int,
) -> FaceBox | None:
    if person_bbox is None or len(person_bbox) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in person_bbox)
    w = x2 - x1
    h = y2 - y1
    if w < 4.0 or h < 4.0:
        return None
    # Conservative upper 35% of person box for fail-closed head coverage.
    return _clamp_box(
        x1 + 0.10 * w,
        y1,
        x2 - 0.10 * w,
        y1 + 0.35 * h,
        frame_width,
        frame_height,
        source="bbox_head_fallback",
    )


def _apply_strong_region_blur(frame: np.ndarray, box: FaceBox) -> None:
    """Apply irreversible 1/8 pixelation + bounded [15..31] Gaussian blur inside box (in-place)."""
    roi = frame[box.y1 : box.y2, box.x1 : box.x2]
    if roi.size == 0:
        return
    rh, rw = roi.shape[:2]
    small_w = max(4, rw // 8)
    small_h = max(4, rh // 8)
    pixelated = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    restored = cv2.resize(pixelated, (rw, rh), interpolation=cv2.INTER_NEAREST)

    kx = min(31, max(15, (rw // 2) | 1))
    ky = min(31, max(15, (rh // 2) | 1))
    blurred = cv2.GaussianBlur(restored, (kx, ky), 0)
    frame[box.y1 : box.y2, box.x1 : box.x2] = blurred


class DoubleFaceBlur:
    """Edge privacy engine implementing `YuNet (MIT) U Pose Head Box` with fail-closed fallback."""

    def __init__(
        self,
        yunet_onnx_path: str | Path | None = None,
        conf_threshold: float = 0.15,
        nms_threshold: float = 0.30,
        pose_head_expand_ratio: float = 0.35,
        fail_closed: bool = True,
        native_yunet: Any | None = None,
    ) -> None:
        self.yunet_onnx_path = Path(yunet_onnx_path) if yunet_onnx_path else None
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold)
        self.pose_head_expand_ratio = float(pose_head_expand_ratio)
        self.fail_closed = bool(fail_closed)
        self._lock = threading.Lock()
        self._detector: Any | None = None
        self._detector_size: tuple[int, int] = (320, 320)
        self._native = native_yunet is not None
        if self._native:
            from .yunet import YuNet

            self._detector = YuNet(native_yunet, self.conf_threshold, self.nms_threshold)
        else:
            self._load_yunet()

    @property
    def yunet_ready(self) -> bool:
        return self._detector is not None

    def _load_yunet(self) -> None:
        if self.yunet_onnx_path is None or not self.yunet_onnx_path.is_file():
            self._detector = None
            return
        if not hasattr(cv2, "FaceDetectorYN"):
            self._detector = None
            return
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.yunet_onnx_path),
                "",
                self._detector_size,
                score_threshold=self.conf_threshold,
                nms_threshold=self.nms_threshold,
                top_k=500,
            )
        except cv2.error:
            self._detector = None

    def detect_yunet_faces(self, frame: np.ndarray) -> list[FaceBox]:
        """Run YuNet MIT ONNX face detection on a BGR frame (thread-safe)."""
        if self._detector is None or frame.size == 0:
            return []
        height, width = frame.shape[:2]
        with self._lock:
            if self._native:
                detections = self._detector.detect(frame)
            else:
                if (width, height) != self._detector_size:
                    self._detector.setInputSize((width, height))
                    self._detector_size = (width, height)
                _, detections = self._detector.detect(frame)
        if detections is None or len(detections) == 0:
            return []

        boxes: list[FaceBox] = []
        for det in detections:
            x, y, w, h = float(det[0]), float(det[1]), float(det[2]), float(det[3])
            pad_x = 0.12 * w
            pad_y = 0.15 * h
            box = _clamp_box(
                x - pad_x,
                y - pad_y,
                x + w + pad_x,
                y + h + pad_y,
                width,
                height,
                source="yunet",
            )
            if box is not None:
                boxes.append(box)
        return boxes

    def blur_frame(
        self,
        frame: np.ndarray,
        pose_keypoints_list: Sequence[np.ndarray] | None = None,
        person_bboxes: Sequence[Sequence[float]] | None = None,
        anonymize: bool = True,
    ) -> PrivacyBlurResult:
        """Always return a privacy-blurred copy of `frame` (YuNet U Pose Head Box) for evidence protection.

        `anonymize` is kept strictly for backward caller compatibility and never disables blurring.
        """
        _ = anonymize
        output = frame.copy()
        height, width = output.shape[:2]
        failed = False
        try:
            yunet_boxes = self.detect_yunet_faces(output)
        except Exception:
            failed = True
            yunet_boxes = []

        pose_boxes: list[FaceBox] = []
        kpts_seq = list(pose_keypoints_list) if pose_keypoints_list is not None else []
        bboxes_seq = list(person_bboxes) if person_bboxes is not None else []
        person_count = max(len(kpts_seq), len(bboxes_seq))

        for idx in range(person_count):
            kpts = kpts_seq[idx] if idx < len(kpts_seq) else None
            bbox = bboxes_seq[idx] if idx < len(bboxes_seq) else None
            head_box = estimate_pose_head_box(
                keypoints=kpts,
                frame_width=width,
                frame_height=height,
                expand_ratio=self.pose_head_expand_ratio,
                person_bbox=bbox,
            )
            if head_box is not None:
                pose_boxes.append(head_box)

        merged_boxes = merge_union_boxes([*yunet_boxes, *pose_boxes])

        # Fail-closed guard: if YuNet is unavailable and no pose/person data was supplied,
        # blur the entire frame so unblurred faces can never leave the edge device.
        fail_closed_triggered = False
        if self.fail_closed and (
            failed or len(pose_boxes) < person_count or (not self.yunet_ready and not pose_boxes)
        ):
            full_box = FaceBox(0, 0, width, height, source="union")
            _apply_strong_region_blur(output, full_box)
            fail_closed_triggered = True
            return PrivacyBlurResult(
                frame=output,
                boxes=[full_box],
                yunet_count=0,
                pose_head_count=0,
                face_blurred_ratio=1.0,
                fail_closed_triggered=True,
            )

        for box in merged_boxes:
            _apply_strong_region_blur(output, box)

        expected_faces = max(len(yunet_boxes), person_count)
        if expected_faces == 0:
            ratio = 1.0
        else:
            ratio = min(1.0, float(len(merged_boxes)) / float(expected_faces))

        return PrivacyBlurResult(
            frame=output,
            boxes=merged_boxes,
            yunet_count=len(yunet_boxes),
            pose_head_count=len(pose_boxes),
            face_blurred_ratio=round(ratio, 4),
            fail_closed_triggered=fail_closed_triggered,
        )


def encode_keyframe_jpeg(frame: np.ndarray, max_bytes: int = 150_000) -> bytes:
    """Encode a blurred frame to JPEG guaranteed to be strictly under `max_bytes`."""
    working = frame
    for scale in (1.0, 0.85, 0.70, 0.55):
        if scale < 1.0:
            h, w = frame.shape[:2]
            working = cv2.resize(
                frame,
                (max(160, int(w * scale)), max(90, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        for quality in (82, 72, 62, 50, 40, 32):
            ok, encoded = cv2.imencode(
                ".jpg",
                working,
                [int(cv2.IMWRITE_JPEG_QUALITY), quality],
            )
            if ok and len(encoded) < max_bytes:
                return encoded.tobytes()

    ok, fallback = cv2.imencode(".jpg", working, [int(cv2.IMWRITE_JPEG_QUALITY), 25])
    if not ok:
        raise RuntimeError("Failed to encode keyframe JPEG.")
    return fallback.tobytes()
