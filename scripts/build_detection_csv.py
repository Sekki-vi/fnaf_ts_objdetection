#!/usr/bin/env python3
"""Run YOLO on extracted frames and build per-frame detection CSVs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "frames_manifest.csv"
DEFAULT_FRAMES_DIR = PROJECT_ROOT / "data" / "processed" / "frames"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "frame_detections.csv"
DEFAULT_EVENTS_OUTPUT = PROJECT_ROOT / "data" / "processed" / "detection_events.csv"
PERSON_CLASS_ID = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO person detection on frames and write CSV outputs."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to frames_manifest.csv.",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=DEFAULT_FRAMES_DIR,
        help="Directory containing extracted frame images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output path for per-frame detections CSV.",
    )
    parser.add_argument(
        "--events-output",
        type=Path,
        default=DEFAULT_EVENTS_OUTPUT,
        help="Output path for derived scene events CSV.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="YOLO model weights.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.80,
        help="Confidence threshold for person detections.",
    )
    parser.add_argument(
        "--min-event-frames",
        type=int,
        default=5,
        help="Consecutive non-scene frames required to end an event.",
    )
    return parser.parse_args()


def load_manifest(manifest_path: Path, frames_dir: Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    required = {"frame_index", "filename", "timestamp_sec", "timestamp_ms"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    manifest = manifest.sort_values("frame_index").reset_index(drop=True)
    frame_paths = [frames_dir / name for name in manifest["filename"]]
    missing_files = [str(path) for path in frame_paths if not path.exists()]
    if missing_files:
        raise FileNotFoundError(
            f"Missing {len(missing_files)} frame files. First missing: {missing_files[0]}"
        )
    manifest["frame_path"] = frame_paths
    return manifest


def confidence_stats(boxes) -> tuple[float, float]:
    if boxes is None or len(boxes) == 0:
        return 0.0, 0.0
    confidences = boxes.conf.cpu().numpy()
    return float(confidences.max()), float(confidences.mean())


def run_detection(
    manifest: pd.DataFrame,
    model_name: str,
    conf: float,
) -> pd.DataFrame:
    model = YOLO(model_name)
    frame_paths = [str(path) for path in manifest["frame_path"]]

    rows: list[dict] = []
    results = model.predict(
        source=frame_paths,
        conf=conf,
        classes=[PERSON_CLASS_ID],
        verbose=False,
        stream=True,
    )

    for manifest_row, result in zip(manifest.itertuples(index=False), results):
        person_count = len(result.boxes)
        max_conf, mean_conf = confidence_stats(result.boxes)

        rows.append(
            {
                "frame_index": manifest_row.frame_index,
                "filename": manifest_row.filename,
                "timestamp_sec": manifest_row.timestamp_sec,
                "timestamp_ms": manifest_row.timestamp_ms,
                "person_count": person_count,
                "has_three_persons": int(person_count == 3),
                "person_count_ge3": int(person_count >= 3),
                "max_person_conf": round(max_conf, 6),
                "mean_person_conf": round(mean_conf, 6),
                "model_name": model_name,
                "conf_threshold": conf,
            }
        )

    if len(rows) != len(manifest):
        raise RuntimeError(
            f"Detection row count ({len(rows)}) does not match manifest ({len(manifest)})."
        )

    return pd.DataFrame(rows)


def extract_events(
    detections: pd.DataFrame,
    min_event_frames: int,
) -> pd.DataFrame:
    if min_event_frames < 1:
        raise ValueError("min_event_frames must be at least 1.")

    events: list[dict] = []
    in_event = False
    event_start_idx: int | None = None
    event_start_ts: float | None = None
    event_start_frame: int | None = None
    event_peak_count = 0
    zero_streak = 0

    for row in detections.itertuples(index=False):
        is_scene = bool(row.has_three_persons)

        if is_scene:
            zero_streak = 0
            if not in_event:
                in_event = True
                event_start_idx = len(events) + 1
                event_start_ts = float(row.timestamp_sec)
                event_start_frame = int(row.frame_index)
                event_peak_count = int(row.person_count)
            else:
                event_peak_count = max(event_peak_count, int(row.person_count))
            continue

        if in_event:
            zero_streak += 1
            if zero_streak >= min_event_frames:
                end_ts = float(row.timestamp_sec)
                duration = end_ts - float(event_start_ts)
                events.append(
                    {
                        "event_index": event_start_idx,
                        "start_frame_index": event_start_frame,
                        "start_timestamp_sec": round(float(event_start_ts), 6),
                        "duration_sec": round(max(duration, 0.0), 6),
                        "peak_person_count": event_peak_count,
                    }
                )
                in_event = False
                event_start_idx = None
                event_start_ts = None
                event_start_frame = None
                event_peak_count = 0
                zero_streak = 0

    if in_event and event_start_ts is not None:
        last_row = detections.iloc[-1]
        duration = float(last_row.timestamp_sec) - float(event_start_ts)
        events.append(
            {
                "event_index": event_start_idx,
                "start_frame_index": event_start_frame,
                "start_timestamp_sec": round(float(event_start_ts), 6),
                "duration_sec": round(max(duration, 0.0), 6),
                "peak_person_count": event_peak_count,
            }
        )

    return pd.DataFrame(events)


def validate_outputs(
    detections: pd.DataFrame,
    events: pd.DataFrame,
    manifest_count: int,
) -> None:
    if len(detections) != manifest_count:
        raise AssertionError(
            f"Expected {manifest_count} detection rows, got {len(detections)}."
        )

    if not detections["timestamp_sec"].is_monotonic_increasing:
        raise AssertionError("timestamp_sec is not monotonically increasing.")

    if len(events) == 0:
        print(
            "Warning: no 3-person scene events detected.",
            file=sys.stderr,
        )
    elif len(events) < 2 or len(events) > 5:
        print(
            f"Warning: detected {len(events)} events; expected roughly 3-4.",
            file=sys.stderr,
        )


def print_summary(detections: pd.DataFrame, events: pd.DataFrame) -> None:
    three_person_frames = int(detections["has_three_persons"].sum())
    ge_three_frames = int(detections["person_count_ge3"].sum())

    print("Detection CSV build complete")
    print(f"  Frames processed: {len(detections)}")
    print(f"  Frames with person_count == 3: {three_person_frames}")
    print(f"  Frames with has_three_persons == 1: {three_person_frames}")
    print(f"  Frames with person_count >= 3: {ge_three_frames}")
    print(f"  Events detected: {len(events)}")

    if not events.empty:
        print("  Event start times (sec):")
        for row in events.itertuples(index=False):
            print(
                f"    event {row.event_index}: "
                f"t={row.start_timestamp_sec:.3f}, "
                f"duration={row.duration_sec:.3f}s, "
                f"peak_person_count={row.peak_person_count}"
            )

        if len(events) > 1:
            intervals = events["start_timestamp_sec"].diff().dropna()
            print("  Inter-event intervals (sec):")
            for idx, interval in intervals.items():
                print(f"    after event {idx}: {interval:.3f}s")

    print(
        "  Expected scene starts (~17s cadence): "
        "~0s, ~17s, ~34s, ~51s (manual spot-check recommended)"
    )


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest, args.frames_dir)
    detections = run_detection(manifest, args.model, args.conf)
    events = extract_events(detections, args.min_event_frames)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    detections.to_csv(args.output, index=False)
    events.to_csv(args.events_output, index=False)

    validate_outputs(detections, events, len(manifest))
    print_summary(detections, events)
    print(f"  Frame detections: {args.output}")
    print(f"  Detection events: {args.events_output}")


if __name__ == "__main__":
    main()
