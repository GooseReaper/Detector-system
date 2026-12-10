# Detector-system

Detects and tracks objects in video: vehicles, people, animals, buildings, trees, and electronics (cameras, computers, phones). It works on a video file, a webcam, or a live stream (RTSP, RTMP, HTTP, UDP), draws labeled boxes with tracking IDs, and shows live per-category counts.

It uses an open-vocabulary **YOLO-World** model by default, so you can detect anything you can name in text with `--extra`.

## Features

- Video file, webcam index, or stream URL as input
- Object tracking with persistent IDs and unique-object counts
- Add your own classes at runtime: `--extra "drone,backpack,traffic cone"`
- Save the annotated video and a per-detection CSV log
- Runs on CPU, NVIDIA CUDA, or Apple Silicon (`--device cpu | 0 | mps`)
- Live keyboard controls for categories, confidence, tracking, snapshots and pause

## Install

```bash
pip install ultralytics opencv-python
```

The model weights download automatically on first run.

## Usage

```bash
python detect.py --source 0 --show                                  # webcam
python detect.py --source flight.mp4 --save out.mp4 --csv log.csv   # file, save outputs
python detect.py --source 0 --show --extra "drone,backpack"         # custom classes
python detect.py --source 0 --show --model yolo11n.pt               # faster, COCO classes only
```

### Live controls (with `--show`)

| Key | Action |
| --- | --- |
| `1`–`7` | Toggle a category |
| `+` / `-` | Raise / lower confidence threshold |
| `[` / `]` | Shrink / enlarge the stats panel |
| `t` | Toggle tracking |
| `s` | Save a snapshot PNG |
| `space` | Pause / resume |
| `h` | Hide / show help |
| `q` | Quit |

## Built with

Python · OpenCV · Ultralytics YOLO-World
