#!/usr/bin/env python3
"""Flask app that live-streams YOLO detection on the trimmed project video.

Mirrors scripts/yolo_detect.py (yolo11n, conf=0.25, all COCO classes) but
serves the annotated frames to the browser as an MJPEG stream so the video is
shown "as it is generated".
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
from flask import Flask, Response, render_template, request
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
VIDEO_PATH = PROJECT_ROOT / "data" / "processed" / "trimmed_0-56s_cropped.mp4"
MODEL_NAME = "yolo11n.pt"
DEFAULT_CONF = 0.25

app = Flask(__name__)
model = YOLO(MODEL_NAME)


def gen_frames(conf: float):
    """Yield annotated JPEG frames as an MJPEG multipart stream."""
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_delay = 1.0 / fps

    try:
        while True:
            start = time.time()
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            result = model(frame, conf=conf, verbose=False)[0]
            annotated = result.plot()

            cv2.putText(
                annotated,
                f"detections: {len(result.boxes)}  (conf >= {conf:.2f})",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            ok, buffer = cv2.imencode(".jpg", annotated)
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )

            elapsed = time.time() - start
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)
    finally:
        cap.release()


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_name=MODEL_NAME,
        video_name=VIDEO_PATH.name,
        default_conf=DEFAULT_CONF,
    )


@app.route("/video_feed")
def video_feed():
    try:
        conf = float(request.args.get("conf", DEFAULT_CONF))
    except (TypeError, ValueError):
        conf = DEFAULT_CONF
    conf = min(max(conf, 0.05), 0.95)

    return Response(
        gen_frames(conf),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
