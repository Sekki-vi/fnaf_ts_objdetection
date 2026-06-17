#!/usr/bin/env python3
"""Generate graph and detection image assets for the project presentation.

Saves all PNGs to presentation/assets/. Reuses the existing detection CSVs so
no full re-run of YOLO over every frame is required. The annotated detection
frames run YOLO only on the three event frames (fast); if the model cannot be
loaded, plain frames are saved as a fallback.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FRAMES_DIR = PROCESSED / "frames"
ASSETS_DIR = PROJECT_ROOT / "presentation" / "assets"
SOURCE_VIDEO = (
    PROJECT_ROOT
    / "data"
    / "Five Nights at Freddy's Timelapse Animation - Borck Unleashed (720p).mp4"
)

EVENT_FRAMES = [481, 1021, 1521]
DECOMP_PERIOD = 48
ARIMA_ORDER = (16, 1, 1)
FORECAST_STEPS = 48

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


def load_detections() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "frame_detections.csv")


def load_events() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "detection_events.csv")


def save(fig: plt.Figure, name: str) -> None:
    out = ASSETS_DIR / name
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out.relative_to(PROJECT_ROOT)}")


def plot_person_count_timeline(det: pd.DataFrame, events: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(det["timestamp_sec"], det["person_count"], lw=1.0, color="#1f77b4")
    for row in events.itertuples(index=False):
        ax.axvspan(
            row.start_timestamp_sec,
            row.start_timestamp_sec + row.duration_sec,
            color="#ff7f0e",
            alpha=0.25,
        )
    ax.axhline(3, color="#d62728", ls="--", lw=1, alpha=0.7, label="3 persons (target)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Detected persons")
    ax.set_title("Detected Person Count Over Time (shaded = 3-person scene events)")
    ax.legend(loc="upper right")
    save(fig, "person_count_timeline.png")


def plot_binary_timeline(det: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.step(
        det["timestamp_sec"],
        det["has_three_persons"],
        where="post",
        color="#2ca02c",
        lw=1.4,
    )
    ax.fill_between(
        det["timestamp_sec"],
        det["has_three_persons"],
        step="post",
        color="#2ca02c",
        alpha=0.3,
    )
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("has_three_persons")
    ax.set_yticks([0, 1])
    ax.set_title("Recurring Target Scene Signal (binary)")
    save(fig, "binary_timeline.png")


def plot_decomposition(det: pd.DataFrame) -> None:
    from statsmodels.tsa.seasonal import seasonal_decompose

    series = det["has_three_persons"].astype(float)
    decomposition = seasonal_decompose(
        series, period=DECOMP_PERIOD, extrapolate_trend=1
    )

    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(series.values, color="#1f77b4")
    axes[0].set_ylabel("Original")
    axes[1].plot(decomposition.trend, color="#ff7f0e")
    axes[1].set_ylabel("Trend")
    axes[2].plot(decomposition.seasonal, color="#2ca02c")
    axes[2].set_ylabel("Seasonal")
    axes[3].plot(decomposition.resid, color="#d62728")
    axes[3].set_ylabel("Residual")
    axes[3].set_xlabel("Frame index")
    axes[0].set_title(f"Seasonal Decomposition (period = {DECOMP_PERIOD} frames)")
    save(fig, "seasonal_decomposition.png")

    return decomposition


def plot_acf_pacf(det: pd.DataFrame, decomposition) -> None:
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    resid = pd.Series(decomposition.resid).fillna(0.0)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
    plot_acf(resid, lags=20, zero=False, ax=ax1)
    ax1.set_title("Autocorrelation (ACF) of residuals")
    plot_pacf(resid, lags=20, zero=False, ax=ax2, method="ywm")
    ax2.set_title("Partial Autocorrelation (PACF) of residuals")
    save(fig, "acf_pacf.png")


def plot_arima_fit_forecast(det: pd.DataFrame, decomposition) -> None:
    from statsmodels.tsa.arima.model import ARIMA

    resid = pd.Series(decomposition.resid).fillna(0.0).reset_index(drop=True)
    model = ARIMA(resid, order=ARIMA_ORDER)
    results = model.fit()

    fitted = results.fittedvalues
    rss = float(np.sum((fitted - resid) ** 2))
    rmse = np.sqrt(rss / len(resid))

    forecast = results.forecast(FORECAST_STEPS)
    future_x = np.arange(len(resid), len(resid) + FORECAST_STEPS)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(resid.index, resid.values, color="#1f77b4", lw=1.0, label="Actual residuals")
    ax.plot(fitted.index, fitted.values, color="#d62728", lw=1.0, label="ARIMA fitted")
    ax.plot(future_x, forecast.values, color="#2ca02c", lw=1.6, label="Forecast")
    ax.axvline(len(resid), color="gray", ls=":", lw=1)
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Residual")
    ax.set_title(
        f"ARIMA{ARIMA_ORDER} Fit and {FORECAST_STEPS}-Step Forecast  (RMSE = {rmse:.3f})"
    )
    ax.legend(loc="upper right")
    save(fig, "arima_forecast.png")
    print(f"  ARIMA RMSE = {rmse:.4f}")


def plot_event_cadence(events: pd.DataFrame) -> None:
    starts = events["start_timestamp_sec"].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 3.2))

    ax.hlines(1, 0, 56, color="#cccccc", lw=2, zorder=1)
    ax.scatter(starts, np.ones_like(starts), s=160, color="#ff7f0e", zorder=3)
    for i, s in enumerate(starts, start=1):
        ax.annotate(
            f"Event {i}\n{s:.1f}s",
            (s, 1),
            textcoords="offset points",
            xytext=(0, 18),
            ha="center",
            fontsize=10,
        )

    for i in range(1, len(starts)):
        mid = (starts[i] + starts[i - 1]) / 2
        gap = starts[i] - starts[i - 1]
        ax.annotate(
            f"+{gap:.1f}s",
            (mid, 1),
            textcoords="offset points",
            xytext=(0, -28),
            ha="center",
            color="#1f77b4",
            fontsize=11,
            fontweight="bold",
        )
        ax.annotate(
            "",
            xy=(starts[i], 0.94),
            xytext=(starts[i - 1], 0.94),
            arrowprops=dict(arrowstyle="<->", color="#1f77b4"),
        )

    ax.set_xlim(0, 56)
    ax.set_ylim(0.8, 1.25)
    ax.set_yticks([])
    ax.set_xlabel("Time (seconds)")
    ax.set_title("Recurring Scene Cadence (~17s interval)")
    save(fig, "event_cadence.png")


def generate_preprocessing_before_after() -> None:
    import cv2

    meta = json.loads((PROCESSED / "crop_metadata.json").read_text())
    crop_top = meta["crop_top"]
    crop_bottom = meta["crop_bottom"]

    cap = cv2.VideoCapture(str(SOURCE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, EVENT_FRAMES[1])
    ok, raw = cap.read()
    cap.release()
    if not ok:
        print("  WARNING: could not read source video; skipping before/after")
        return

    raw_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    cropped_rgb = raw_rgb[crop_top:crop_bottom, :]

    fig, axes = plt.subplots(2, 1, figsize=(8, 7))
    axes[0].imshow(raw_rgb)
    axes[0].set_title("Before: raw 1280x720 (letterbox + watermark bar)")
    axes[0].axis("off")
    axes[1].imshow(cropped_rgb)
    axes[1].set_title(
        f"After: cropped {meta['cropped_width']}x{meta['cropped_height']} (content only)"
    )
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "preprocessing_before_after.png", bbox_inches="tight")
    plt.close(fig)
    print("  saved presentation/assets/preprocessing_before_after.png")


def generate_annotated_detections() -> None:
    import cv2

    frame_paths = [FRAMES_DIR / f"frame_{idx:06d}.jpg" for idx in EVENT_FRAMES]

    try:
        from ultralytics import YOLO

        model = YOLO("yolo11n.pt")
        results = model.predict(
            source=[str(p) for p in frame_paths],
            conf=0.80,
            classes=[0],
            verbose=False,
        )
        annotated = []
        for result in results:
            bgr = result.plot()
            annotated.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            counts = len(result.boxes)
            print(f"  annotated frame: {counts} persons")
    except Exception as exc:  # noqa: BLE001
        print(f"  WARNING: YOLO unavailable ({exc}); using plain frames")
        annotated = [
            cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in frame_paths
        ]

    fig, axes = plt.subplots(3, 1, figsize=(8, 10))
    times = [16.0, 34.0, 50.7]
    for ax, img, t in zip(axes, annotated, times):
        ax.imshow(img)
        ax.set_title(f"3-person scene detected at ~{t:.0f}s")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "annotated_detections.png", bbox_inches="tight")
    plt.close(fig)
    print("  saved presentation/assets/annotated_detections.png")


def generate_pipeline_diagram() -> None:
    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.axis("off")
    steps = [
        "Source\nVideo",
        "Trim +\nCrop",
        "Frame\nExtraction",
        "YOLO\nDetection",
        "Per-frame\nCSV",
        "Time-Series\nForecast",
    ]
    n = len(steps)
    for i, label in enumerate(steps):
        x = i / (n - 1) * 10
        box = plt.Rectangle(
            (x - 0.75, 0.3), 1.5, 1.0, fc="#e8f0fe", ec="#1f77b4", lw=1.8, zorder=2
        )
        ax.add_patch(box)
        ax.text(x, 0.8, label, ha="center", va="center", fontsize=10, zorder=3)
        if i < n - 1:
            ax.annotate(
                "",
                xy=((i + 1) / (n - 1) * 10 - 0.78, 0.8),
                xytext=(x + 0.78, 0.8),
                arrowprops=dict(arrowstyle="->", color="#555", lw=1.6),
            )
    ax.set_xlim(-1.2, 11.2)
    ax.set_ylim(0, 1.6)
    fig.savefig(ASSETS_DIR / "pipeline_diagram.png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    print("  saved presentation/assets/pipeline_diagram.png")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    det = load_detections()
    events = load_events()

    print("Generating graph assets...")
    plot_person_count_timeline(det, events)
    plot_binary_timeline(det)
    decomposition = plot_decomposition(det)
    plot_acf_pacf(det, decomposition)
    plot_arima_fit_forecast(det, decomposition)
    plot_event_cadence(events)

    print("Generating diagram...")
    generate_pipeline_diagram()

    print("Generating image assets...")
    generate_preprocessing_before_after()
    generate_annotated_detections()

    print(f"\nAll assets written to {ASSETS_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
