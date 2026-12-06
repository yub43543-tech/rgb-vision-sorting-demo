# RGB Vision Sorting Demo

A small, runnable OpenCV demo of the perception front-end used in a
color-sorting robot cell: detect colored workpieces in an RGB frame,
locate them, and decide which sorting bin each one belongs to.

This is the classical-vision counterpart of the perception module in my
Smart Factory project work (mobile robot + RGB perception + dual-arm
grasping). It is intentionally dependency-light and deterministic so it
can be run and verified anywhere, including headless CI machines.

## Pipeline

```
frame (webcam / image / synthetic)
  -> BGR to HSV conversion
  -> per-color HSV thresholding (red uses two hue ranges, it wraps)
  -> morphological open/close to remove speckle noise
  -> contour extraction + area filter
  -> per-object: color, centroid, bounding box
  -> sorting decision: color -> target bin, centroid x -> conveyor zone
  -> annotated image + detections.json
```

## Why zones and bins?

In the real cell, the vision module does not drive the arm directly. It
publishes a structured result — *what* the object is and *where* it is —
and the task layer turns that into a pick-and-place job:

| Vision output        | Robot-side meaning                                  |
|----------------------|-----------------------------------------------------|
| `color`              | which bin / gripper program to use                  |
| `centroid_x/y`       | image-space pick point (calibrated to robot frame)  |
| `zone` (L/C/R third) | coarse position for approach planning               |
| `bbox`, `area`       | sanity check: object fully in view, expected size   |

`detections.json` in this repo is exactly that interface, in miniature.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python demo.py --synthetic        # generated test scene (no camera needed)
python demo.py --image frame.png  # any image file
python demo.py --camera 0         # webcam (needs a display)
```

Outputs are written to `output/`: `annotated.png` (boxes, centroids,
labels) and `detections.json`.

## Verified run (synthetic scene)

The synthetic scene contains four blocks — red (left), green (center),
blue (right), yellow (center, lower). Actual output of
`python demo.py --synthetic` (OpenCV 5.1, headless):

```
[synthetic] detected 4 object(s)
  red    centroid=( 165, 275) zone=LEFT   -> BIN_RED  area=22500px
  green  centroid=( 480, 255) zone=CENTER -> BIN_GREEN  area=22500px
  yellow centroid=( 485, 450) zone=CENTER -> BIN_YELLOW  area=11000px
  blue   centroid=( 795, 285) zone=RIGHT  -> BIN_BLUE  area=22500px
```

All four objects are detected with the correct color and zone.

## Layout

```
demo.py                  CLI entry point
src/vision_sorting.py    detection + classification + scene generator
requirements.txt         opencv-python-headless, numpy
output/                  generated results (git-ignored)
```

## Limitations / next steps

- HSV thresholds assume reasonably saturated workpieces and controlled
  lighting; a production cell would add white-balance/exposure locking
  and a camera-to-robot calibration step (homography) before grasping.
- Color alone cannot distinguish same-color parts; the natural extension
  is shape/template matching or a small learned classifier on crops.

## 中文说明

这是一个可直接运行的 OpenCV 小型演示，复现了智能工厂分拣单元中视觉
前端的核心流程：对 RGB 图像做 HSV 颜色阈值分割，提取轮廓得到每个
工件的颜色、质心和外接矩形，再按颜色决定目标料箱、按质心横坐标决定
传送带分区，输出标注图和结构化的 `detections.json`。该 JSON 即视觉
模块与机器人任务层之间的接口雏形。`--synthetic` 模式可在无摄像头
的机器上生成测试场景并完成端到端验证（结果见上文 Verified run）。

## License

MIT
