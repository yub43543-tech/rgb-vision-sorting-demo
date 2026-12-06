#!/usr/bin/env python3
"""Command-line entry point for the RGB vision sorting demo.

Usage:
    python demo.py --synthetic            # generate test scene, run, save output
    python demo.py --image path/to.png    # run on an existing image
    python demo.py --camera 0             # run on a webcam (needs a display)

Outputs (written to ./output/):
    annotated.png   frame with boxes / centroids / labels drawn
    detections.json machine-readable detection list (robot-side input)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent / "src"))
from vision_sorting import (annotate, detect_objects, make_synthetic_image,
                            report_json)

OUT_DIR = Path(__file__).parent / "output"


def run(frame, tag: str) -> int:
    detections = detect_objects(frame)
    OUT_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT_DIR / "annotated.png"), annotate(frame, detections))
    (OUT_DIR / "detections.json").write_text(report_json(detections))

    print(f"[{tag}] detected {len(detections)} object(s)")
    for d in detections:
        print(f"  {d.color:6s} centroid=({d.centroid_x:4d},{d.centroid_y:4d}) "
              f"zone={d.zone:6s} -> {d.target_bin}  area={d.area}px")
    print(f"wrote {OUT_DIR / 'annotated.png'} and {OUT_DIR / 'detections.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true",
                       help="generate a synthetic test scene (headless-safe)")
    group.add_argument("--image", metavar="PATH", help="image file to process")
    group.add_argument("--camera", metavar="INDEX", type=int,
                       help="webcam index (requires a display)")
    args = ap.parse_args()

    if args.synthetic:
        return run(make_synthetic_image(), "synthetic")
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"error: cannot read image {args.image}", file=sys.stderr)
            return 1
        return run(frame, f"image:{args.image}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"error: cannot open camera {args.camera}", file=sys.stderr)
        return 1
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print("error: camera returned no frame", file=sys.stderr)
        return 1
    return run(frame, f"camera:{args.camera}")


if __name__ == "__main__":
    raise SystemExit(main())
