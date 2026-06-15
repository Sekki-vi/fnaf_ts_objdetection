#!/usr/bin/env python3
"""Extract frames from a video with time trim and letterbox crop."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


DEFAULT_INPUT = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "Five Nights at Freddy's Timelapse Animation - Borck Unleashed (720p).mp4"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
CONTENT_ROW_FRACTION = 0.01
MIN_LETTERBOX_PX = 5
SAMPLE_FRAME_COUNT = 5
OVERLAY_SAMPLE_COUNT = 30
OVERLAY_ROW_MEAN_MAX = 5
OVERLAY_ROW_STD_MAX = 8
OVERLAY_ROW_CONSENSUS = 1.0


@dataclass(frozen=True)
class CropBounds:
    crop_top: int
    crop_bottom: int
    original_width: int
    original_height: int
    overlay_bar_top: int | None = None

    @property
    def cropped_width(self) -> int:
        return self.original_width

    @property
    def cropped_height(self) -> int:
        return self.crop_bottom - self.crop_top

    def to_dict(self) -> dict:
        result = {
            "original_width": self.original_width,
            "original_height": self.original_height,
            "crop_top": self.crop_top,
            "crop_bottom": self.crop_bottom,
            "cropped_width": self.cropped_width,
            "cropped_height": self.cropped_height,
        }
        if self.overlay_bar_top is not None:
            result["overlay_bar_top"] = self.overlay_bar_top
        return result

    def apply(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.crop_top : self.crop_bottom, :]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trim video, crop letterbox bars, and extract frames."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to source MP4.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for processed outputs.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=56.0,
        help="Keep only frames before this timestamp.",
    )
    parser.add_argument(
        "--save-trimmed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write trimmed and cropped MP4 for review.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality for extracted frames (0-100).",
    )
    parser.add_argument(
        "--crop-top",
        type=int,
        default=None,
        help="Manual crop top row (inclusive). Overrides auto-detection.",
    )
    parser.add_argument(
        "--crop-bottom",
        type=int,
        default=None,
        help="Manual crop bottom row (exclusive). Overrides auto-detection.",
    )
    parser.add_argument(
        "--black-threshold",
        type=int,
        default=10,
        help="Max pixel brightness (0-255) to treat as black.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing frame files and outputs.",
    )
    return parser.parse_args()


def open_video(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    return cap


def read_frame_at(cap: cv2.VideoCapture, frame_index: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    if not ok:
        return None
    return frame


def is_overlay_row(row: np.ndarray, x_start: int, x_end: int) -> bool:
    """True for letterbox padding, watermark text rows, or the bar beneath them."""
    center = row[x_start:x_end]
    if center.mean() < OVERLAY_ROW_MEAN_MAX and center.std() < OVERLAY_ROW_STD_MAX:
        return True
    if row.mean() < 60 and np.mean(row > 120) < 0.25:
        return True
    return False


def detect_overlay_bar_top(
    cap: cv2.VideoCapture,
    fps: float,
    max_seconds: float,
    sample_count: int = OVERLAY_SAMPLE_COUNT,
) -> int | None:
    """Find the top edge of the fixed bottom overlay/watermark bar."""
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frame = min(total_frames, int(fps * max_seconds))

    if max_frame <= 0:
        return None

    if max_frame == 1:
        indices = [0]
    else:
        indices = np.linspace(0, max_frame - 1, num=min(sample_count, max_frame))
        indices = [int(round(i)) for i in indices]

    row_scores = np.zeros(height, dtype=float)
    x_start = width // 4
    x_end = (width * 3) // 4
    search_start = height // 2

    for index in indices:
        frame = read_frame_at(cap, index)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for y in range(search_start, height):
            if is_overlay_row(gray[y, :], x_start, x_end):
                row_scores[y] += 1

    if row_scores.max() == 0:
        return None

    row_scores /= len(indices)

    for y in range(height - 1, search_start, -1):
        if row_scores[y] < OVERLAY_ROW_CONSENSUS:
            overlay_top = y + 1
            if overlay_top < height:
                return overlay_top
            return None

    return search_start


def find_content_bounds(
    gray: np.ndarray, black_threshold: int
) -> tuple[int, int]:
    row_content = np.mean(gray > black_threshold, axis=1)
    content_rows = np.where(row_content > CONTENT_ROW_FRACTION)[0]
    if content_rows.size == 0:
        return 0, gray.shape[0]
    return int(content_rows[0]), int(content_rows[-1]) + 1


def detect_letterbox_crop(
    cap: cv2.VideoCapture,
    fps: float,
    max_seconds: float,
    black_threshold: int,
    sample_count: int = SAMPLE_FRAME_COUNT,
) -> CropBounds:
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frame = min(total_frames, int(fps * max_seconds))

    if max_frame <= 0:
        raise ValueError("Video has no frames within the trim window.")

    if max_frame == 1:
        indices = [0]
    else:
        indices = np.linspace(0, max_frame - 1, num=min(sample_count, max_frame))
        indices = [int(round(i)) for i in indices]

    tops: list[int] = []
    bottoms: list[int] = []

    for index in indices:
        frame = read_frame_at(cap, index)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        y_top, y_bottom = find_content_bounds(gray, black_threshold)
        tops.append(y_top)
        bottoms.append(y_bottom)

    if not tops:
        raise RuntimeError("Failed to sample frames for letterbox detection.")

    crop_top = int(np.median(tops))
    crop_bottom = int(np.median(bottoms))

    overlay_bar_top = detect_overlay_bar_top(cap, fps, max_seconds)
    if overlay_bar_top is not None and overlay_bar_top < crop_bottom:
        crop_bottom = overlay_bar_top

    return CropBounds(
        crop_top, crop_bottom, width, height, overlay_bar_top=overlay_bar_top
    )


def resolve_crop_bounds(
    cap: cv2.VideoCapture,
    fps: float,
    max_seconds: float,
    black_threshold: int,
    crop_top: int | None,
    crop_bottom: int | None,
) -> CropBounds:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if crop_top is not None and crop_bottom is not None:
        bounds = CropBounds(crop_top, crop_bottom, width, height)
    else:
        bounds = detect_letterbox_crop(cap, fps, max_seconds, black_threshold)

    removed = bounds.crop_top + (height - bounds.crop_bottom)
    if removed < MIN_LETTERBOX_PX:
        print(
            f"Warning: detected letterbox crop removes only {removed}px; "
            "using full frame.",
            file=sys.stderr,
        )
        bounds = CropBounds(0, height, width, height)

    if bounds.cropped_height <= 0:
        raise ValueError("Invalid crop bounds: cropped height must be positive.")

    return bounds


def clear_existing_frames(frames_dir: Path) -> None:
    for path in frames_dir.glob("frame_*.jpg"):
        path.unlink()


def extract_frames(
    input_path: Path,
    output_dir: Path,
    max_seconds: float,
    save_trimmed: bool,
    jpeg_quality: int,
    black_threshold: int,
    crop_top: int | None,
    crop_bottom: int | None,
    overwrite: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    if overwrite:
        clear_existing_frames(frames_dir)

    cap = open_video(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError("Could not determine video FPS.")

    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    original_duration = total_frames / fps if total_frames > 0 else 0.0

    bounds = resolve_crop_bounds(
        cap, fps, max_seconds, black_threshold, crop_top, crop_bottom
    )

    crop_metadata_path = output_dir / "crop_metadata.json"
    crop_metadata_path.write_text(json.dumps(bounds.to_dict(), indent=2) + "\n")

    max_frame_index = int(fps * max_seconds)
    writer: cv2.VideoWriter | None = None
    trimmed_path = output_dir / "trimmed_0-56s_cropped.mp4"

    if save_trimmed:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(trimmed_path),
            fourcc,
            fps,
            (bounds.cropped_width, bounds.cropped_height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {trimmed_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    manifest_rows: list[dict] = []
    frame_index = 0

    while True:
        if frame_index >= max_frame_index:
            break

        ok, frame = cap.read()
        if not ok:
            break

        timestamp_sec = frame_index / fps
        if timestamp_sec >= max_seconds:
            break

        cropped = bounds.apply(frame)
        frame_index += 1
        filename = f"frame_{frame_index:06d}.jpg"
        output_path = frames_dir / filename

        cv2.imwrite(
            str(output_path),
            cropped,
            [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
        )

        if writer is not None:
            writer.write(cropped)

        manifest_rows.append(
            {
                "frame_index": frame_index,
                "filename": filename,
                "timestamp_sec": round(timestamp_sec, 6),
                "timestamp_ms": int(round(timestamp_sec * 1000)),
                "width": bounds.cropped_width,
                "height": bounds.cropped_height,
                "crop_top": bounds.crop_top,
                "crop_bottom": bounds.crop_bottom,
            }
        )

    cap.release()
    if writer is not None:
        writer.release()

    if not manifest_rows:
        raise RuntimeError("No frames were extracted.")

    manifest_path = output_dir / "frames_manifest.csv"
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(manifest_path, index=False)

    validate_outputs(
        manifest_df=manifest_df,
        frames_dir=frames_dir,
        max_seconds=max_seconds,
        fps=fps,
        bounds=bounds,
        original_height=original_height,
    )

    total_bytes = sum(path.stat().st_size for path in frames_dir.glob("*.jpg"))
    last_timestamp = manifest_df["timestamp_sec"].iloc[-1]

    print("Extraction complete")
    print(f"  Input: {input_path}")
    print(f"  FPS: {fps:.3f}")
    print(f"  Original resolution: {original_width}x{original_height}")
    print(f"  Original duration: {original_duration:.2f}s")
    overlay_msg = (
        f", overlay_bar_top={bounds.overlay_bar_top}"
        if bounds.overlay_bar_top is not None
        else ""
    )
    print(
        f"  Crop bounds: top={bounds.crop_top}, bottom={bounds.crop_bottom} "
        f"({bounds.cropped_width}x{bounds.cropped_height}){overlay_msg}"
    )
    print(f"  Frames extracted: {len(manifest_rows)}")
    print(f"  Effective duration: {last_timestamp:.3f}s")
    print(f"  Frames directory: {frames_dir}")
    print(f"  Manifest: {manifest_path}")
    print(f"  Crop metadata: {crop_metadata_path}")
    if save_trimmed:
        print(f"  Trimmed video: {trimmed_path}")
    print(f"  Frame disk usage: {total_bytes / (1024 * 1024):.1f} MB")
    print(
        "  Expected man/officer appearances (~17s intervals): "
        "~0s, ~17s, ~34s, ~51s (manual spot-check recommended)"
    )


def validate_outputs(
    manifest_df: pd.DataFrame,
    frames_dir: Path,
    max_seconds: float,
    fps: float,
    bounds: CropBounds,
    original_height: int,
) -> None:
    if len(manifest_df) < 1:
        raise AssertionError("Expected at least one extracted frame.")

    last_timestamp = float(manifest_df["timestamp_sec"].iloc[-1])
    if last_timestamp >= max_seconds + (1.0 / fps):
        raise AssertionError(
            f"Last frame timestamp {last_timestamp}s exceeds trim window."
        )

    if bounds.crop_top > 0 or bounds.crop_bottom < original_height:
        if bounds.cropped_height >= original_height:
            raise AssertionError(
                "Letterbox crop did not reduce frame height as expected."
            )

    if bounds.cropped_height <= 0:
        raise AssertionError("Cropped height must be positive.")

    if len(manifest_df) != len(list(frames_dir.glob("frame_*.jpg"))):
        raise AssertionError("Manifest row count does not match frame files.")

    first_frame_path = frames_dir / manifest_df["filename"].iloc[0]
    first_frame = cv2.imread(str(first_frame_path), cv2.IMREAD_GRAYSCALE)
    if first_frame is None:
        raise AssertionError(f"Could not read first frame: {first_frame_path}")

    top_row = first_frame[0, :]
    bottom_row = first_frame[-1, :]
    if np.mean(top_row <= 10) > 0.95 and np.mean(bottom_row <= 10) > 0.95:
        print(
            "Warning: first frame still appears to have black bars at top/bottom.",
            file=sys.stderr,
        )

    bottom_left = first_frame[-40:, :400]
    if np.mean(bottom_left > 100) > 0.01:
        print(
            "Warning: first frame bottom-left may still contain watermark text.",
            file=sys.stderr,
        )


def main() -> None:
    args = parse_args()
    extract_frames(
        input_path=args.input,
        output_dir=args.output_dir,
        max_seconds=args.max_seconds,
        save_trimmed=args.save_trimmed,
        jpeg_quality=args.jpeg_quality,
        black_threshold=args.black_threshold,
        crop_top=args.crop_top,
        crop_bottom=args.crop_bottom,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
