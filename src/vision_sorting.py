"""
RGB color-based object detection and sorting-zone classification.

Pipeline (mirrors the perception front-end used in a smart-factory sorting
cell):

    image -> HSV thresholding -> contour extraction -> per-object
    (color, centroid, bbox) -> sorting-zone classification -> report

The detected objects are classified two ways:

* by COLOR  -> which bin / gripper program the robot should use
* by ZONE   -> which third of the conveyor view (LEFT / CENTER / RIGHT)
               the object centroid falls in, i.e. a coarse pick position

The module works on a webcam frame, an image file, or a generated synthetic
test image (used for the headless self-test in this repo).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np

# HSV ranges (OpenCV hue scale 0-179). Red wraps around the hue axis, so it
# needs two ranges that are merged afterwards.
COLOR_RANGES = {
    "red": [((0, 90, 70), (10, 255, 255)), ((170, 90, 70), (179, 255, 255))],
    "green": [((40, 70, 60), (85, 255, 255))],
    "blue": [((95, 90, 60), (130, 255, 255))],
    "yellow": [((20, 90, 90), (35, 255, 255))],
}

# Minimum contour area (px^2) to count as a real object; filters sensor noise.
MIN_AREA = 800


@dataclass
class Detection:
    color: str
    zone: str  # LEFT / CENTER / RIGHT third of the frame
    centroid_x: int
    centroid_y: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    area: int

    @property
    def target_bin(self) -> str:
        """Sorting bin the robot should deliver this object to."""
        return f"BIN_{self.color.upper()}"


def classify_zone(cx: int, frame_width: int) -> str:
    third = frame_width / 3.0
    if cx < third:
        return "LEFT"
    if cx < 2 * third:
        return "CENTER"
    return "RIGHT"


def detect_objects(bgr: np.ndarray) -> list[Detection]:
    """Detect colored blocks in a BGR image and classify them."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)
    detections: list[Detection] = []

    for color, ranges in COLOR_RANGES.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        # Clean up speckle noise before contour extraction.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = int(cv2.contourArea(cnt))
            if area < MIN_AREA:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            m = cv2.moments(cnt)
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            detections.append(Detection(
                color=color,
                zone=classify_zone(cx, bgr.shape[1]),
                centroid_x=cx,
                centroid_y=cy,
                bbox=(x, y, w, h),
                area=area,
            ))

    detections.sort(key=lambda d: d.centroid_x)
    return detections


def annotate(bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draw bounding boxes, centroids and labels on a copy of the frame."""
    out = bgr.copy()
    h, w = out.shape[:2]
    for i in range(1, 3):  # zone divider lines
        cv2.line(out, (w * i // 3, 0), (w * i // 3, h), (200, 200, 200), 1)
    for d in detections:
        x, y, bw, bh = d.bbox
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
        cv2.circle(out, (d.centroid_x, d.centroid_y), 5, (0, 0, 255), -1)
        label = f"{d.color} -> {d.target_bin} ({d.zone})"
        cv2.putText(out, label, (x, max(18, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return out


def make_synthetic_image(width: int = 960, height: int = 540) -> np.ndarray:
    """Generate a deterministic test scene: one colored block per zone.

    BGR colors chosen to sit well inside the HSV ranges above.
    """
    img = np.full((height, width, 3), (60, 60, 60), dtype=np.uint8)
    blocks = [  # (BGR color, top-left, size)
        ((0, 0, 220), (90, 200), (150, 150)),      # red,    LEFT
        ((0, 200, 0), (405, 180), (150, 150)),     # green,  CENTER
        ((220, 120, 0), (720, 210), (150, 150)),   # blue,   RIGHT
        ((0, 215, 235), (430, 400), (110, 100)),   # yellow, CENTER (lower)
    ]
    for bgr, (x, y), (bw, bh) in blocks:
        cv2.rectangle(img, (x, y), (x + bw, y + bh), bgr, -1)
    return img


def report_json(detections: list[Detection]) -> str:
    rows = []
    for d in detections:
        row = asdict(d)
        row["target_bin"] = d.target_bin
        rows.append(row)
    return json.dumps(rows, indent=2)
