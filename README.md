# FNAF Timelapse — Object Detection & Time Series

Detect recurring 3-person scenes in a Five Nights at Freddy's timelapse video using YOLO, then build a time-series dataset for forecasting when those scenes appear (~17 second intervals).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the source video at:

```text
data/Five Nights at Freddy's Timelapse Animation - Borck Unleashed (720p).mp4
```

## Pipeline

### 1. Extract frames

Trims to 56 seconds, crops letterbox/watermark bars, extracts every frame:

```bash
python scripts/extract_frames.py --overwrite \
  --input "data/Five Nights at Freddy's Timelapse Animation - Borck Unleashed (720p).mp4"
```

Outputs: `data/processed/frames/`, `data/processed/frames_manifest.csv`

### 2. Run YOLO person detection

```bash
python scripts/build_detection_csv.py --model yolo11n.pt --conf 0.80
```

Outputs: `data/processed/frame_detections.csv`, `data/processed/detection_events.csv`

### 3. Preview detections (optional)

```bash
python scripts/yolo_detect.py
```

### 4. Time series analysis

Pre-built CSVs are included so you can explore without re-running YOLO:

```bash
python scripts/ts_analysis.py
```

## Project structure

```text
fnaf_ts_objdetection/
├── scripts/
│   ├── extract_frames.py       # video → frames + manifest
│   ├── build_detection_csv.py  # YOLO → per-frame CSV + events
│   ├── yolo_detect.py          # interactive preview
│   └── ts_analysis.py          # time series plotting
├── data/
│   └── processed/
│       ├── frames_manifest.csv
│       ├── frame_detections.csv
│       └── detection_events.csv
└── requirements.txt
```

## Detection results

At `conf=0.80`, three 3-person scene events were detected at approximately **16s**, **34s**, and **51s** (~17s cadence).
