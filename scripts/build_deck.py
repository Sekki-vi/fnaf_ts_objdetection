#!/usr/bin/env python3
"""Assemble the project PowerPoint deck from generated assets.

Run scripts/generate_assets.py first to produce presentation/assets/*.png,
then run this to build presentation/FNAF_ObjDetection_TimeSeries.pptx.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS = PROJECT_ROOT / "presentation" / "assets"
OUTPUT = PROJECT_ROOT / "presentation" / "FNAF_ObjDetection_TimeSeries.pptx"
REPO_URL = "https://github.com/Sekki-vi/fnaf_ts_objdetection"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

DARK = RGBColor(0x1A, 0x1A, 0x2E)
ACCENT = RGBColor(0x0F, 0x52, 0xBA)
LIGHT = RGBColor(0xF4, 0xF6, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRAY = RGBColor(0x55, 0x55, 0x55)


def add_background(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_textbox(
    slide,
    text: str,
    left,
    top,
    width,
    height,
    size: int,
    *,
    bold: bool = False,
    color: RGBColor = DARK,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = "Calibri"
    return box


def add_accent_bar(slide) -> None:
    bar = slide.shapes.add_shape(
        1, Inches(0), Inches(0), SLIDE_W, Inches(0.18)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()


def add_bullets(slide, bullets, left, top, width, height, size: int = 18) -> None:
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, (text, level) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        p.space_after = Pt(8)
        run = p.add_run()
        run.text = ("- " if level == 0 else "  - ") + text
        run.font.size = Pt(size if level == 0 else size - 2)
        run.font.color.rgb = DARK if level == 0 else GRAY
        run.font.name = "Calibri"


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def content_slide(prs, title: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, WHITE)
    add_accent_bar(slide)
    add_textbox(
        slide, title, Inches(0.5), Inches(0.32), Inches(12.3), Inches(0.9), 30,
        bold=True, color=DARK,
    )
    return slide


def img(slide, name: str, left, top, width=None, height=None):
    path = ASSETS / name
    kwargs = {}
    if width is not None:
        kwargs["width"] = width
    if height is not None:
        kwargs["height"] = height
    return slide.shapes.add_picture(str(path), left, top, **kwargs)


def build() -> None:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # 1. Title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s, DARK)
    bar = s.shapes.add_shape(1, Inches(0), Inches(3.05), SLIDE_W, Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    add_textbox(
        s, "Object Detection + Time-Series Forecasting",
        Inches(0.8), Inches(2.0), Inches(11.7), Inches(1.1), 40,
        bold=True, color=WHITE, align=PP_ALIGN.CENTER,
    )
    add_textbox(
        s, "Detecting and forecasting a recurring on-screen event in video",
        Inches(0.8), Inches(3.25), Inches(11.7), Inches(0.8), 20,
        color=RGBColor(0xC9, 0xD6, 0xEA), align=PP_ALIGN.CENTER,
    )
    add_textbox(
        s, f"YOLO  -  ARIMA  -  Python   |   {REPO_URL}",
        Inches(0.8), Inches(6.4), Inches(11.7), Inches(0.6), 14,
        color=RGBColor(0x8A, 0x9B, 0xB5), align=PP_ALIGN.CENTER,
    )
    set_notes(
        s,
        "Introduce the project: an end-to-end computer-vision and time-series "
        "pipeline that detects a recurring 3-person scene in a video and forecasts "
        "when it will appear next.",
    )

    # 2. Problem & Motivation
    s = content_slide(prs, "Problem & Motivation")
    add_bullets(
        s,
        [
            ("Video contains a recurring event: a specific 3-person scene that repeats roughly every 17 seconds", 0),
            ("Two distinct ML problems combined:", 0),
            ("Perception - WHERE/WHEN does the event occur? (object detection)", 1),
            ("Forecasting - WHEN will it occur again? (time series)", 1),
            ("Goal: turn raw pixels into a structured signal we can model and predict", 0),
            ("Demonstrates a reusable pattern: detect -> log -> forecast", 0),
        ],
        Inches(0.6), Inches(1.5), Inches(12.0), Inches(5.0), 20,
    )
    set_notes(
        s,
        "The motivation is that many real systems need to both recognize an event "
        "in video and anticipate its recurrence. We use a controlled video where a "
        "3-person scene repeats about every 17 seconds.",
    )

    # 3. Use Case: Security / Surveillance
    s = content_slide(prs, "Use Case: Security & Surveillance")
    add_bullets(
        s,
        [
            ("Surveillance cameras generate continuous footage that is expensive to watch manually", 0),
            ("Detection layer: automatically flag when N people enter a monitored zone (e.g., a suspect escorted by two officers)", 0),
            ("Forecasting layer: learn the cadence of recurring activity", 0),
            ("Patrol rounds, shift changes, scheduled gatherings", 1),
            ("Predict the next occurrence to pre-position staff or alerts", 1),
            ("Value: fewer missed events, proactive instead of reactive monitoring", 0),
            ("This project is a scaled-down proxy for that exact workflow", 0),
        ],
        Inches(0.6), Inches(1.5), Inches(12.0), Inches(5.0), 19,
    )
    set_notes(
        s,
        "Frame the work for security: detection answers 'is the event happening', "
        "forecasting answers 'when will it happen again'. Useful for patrols, shift "
        "changes, and crowd gatherings.",
    )

    # 4. Pipeline Overview
    s = content_slide(prs, "Pipeline Overview")
    img(s, "pipeline_diagram.png", Inches(0.5), Inches(1.6), width=Inches(12.3))
    add_textbox(
        s,
        "Each stage is a small, reproducible script; intermediate results are saved as CSV so stages can run independently.",
        Inches(0.6), Inches(4.6), Inches(12.0), Inches(1.2), 18, color=GRAY,
    )
    set_notes(
        s,
        "Walk left to right: the source video is trimmed and cropped, every frame is "
        "extracted, YOLO detects persons, results are logged to CSV, and the CSV feeds "
        "the time-series forecast.",
    )

    # 5. The Data
    s = content_slide(prs, "The Data")
    add_bullets(
        s,
        [
            ("Source: 720p animated timelapse video (~124s total)", 0),
            ("Frame rate: 29.97 FPS", 0),
            ("Analysis window: first 56 seconds (event stops repeating after that)", 0),
            ("Extracted frames: 1,678 (one row per frame)", 0),
            ("Target scene: man + two officers = exactly 3 persons", 0),
            ("Recurs ~3 times in the window (~17s apart)", 0),
        ],
        Inches(0.6), Inches(1.5), Inches(12.0), Inches(5.0), 20,
    )
    set_notes(
        s,
        "Describe the dataset scale and why we cap at 56 seconds. 1,678 frames is small "
        "enough to process locally yet dense enough for frame-level analysis.",
    )

    # 6. Preprocessing
    s = content_slide(prs, "Preprocessing: Trim & Crop")
    img(s, "preprocessing_before_after.png", Inches(0.5), Inches(1.5), height=Inches(5.6))
    add_bullets(
        s,
        [
            ("Trim to 56s window", 0),
            ("Auto-detect and crop black letterbox bars", 0),
            ("Remove the 'Borck Unleashed' watermark band at the bottom", 0),
            ("Result: 1280x573 content-only frames", 0),
            ("Cleaner input = fewer false detections", 0),
        ],
        Inches(7.2), Inches(1.7), Inches(5.8), Inches(5.0), 18,
    )
    set_notes(
        s,
        "Explain why we crop: the letterbox and watermark add non-content pixels that "
        "can confuse detection and waste compute. Crop bounds are detected automatically.",
    )

    # 7. Frame Extraction & Manifest
    s = content_slide(prs, "Frame Extraction & Manifest")
    add_bullets(
        s,
        [
            ("extract_frames.py writes one JPEG per frame + a manifest CSV", 0),
            ("frames_manifest.csv columns:", 0),
            ("frame_index - join key", 1),
            ("filename - image path", 1),
            ("timestamp_sec / timestamp_ms - time axis for forecasting", 1),
            ("width / height / crop bounds", 1),
            ("Timestamps come straight from frame index / FPS - exact and reproducible", 0),
        ],
        Inches(0.6), Inches(1.5), Inches(12.0), Inches(5.0), 19,
    )
    set_notes(
        s,
        "The manifest is the backbone: it ties each image to a precise timestamp, which "
        "is what makes downstream time-series modeling possible.",
    )

    # 8. Object Detection (YOLO)
    s = content_slide(prs, "Object Detection with YOLO")
    img(s, "annotated_detections.png", Inches(7.3), Inches(1.4), height=Inches(5.8))
    add_bullets(
        s,
        [
            ("Model: YOLO11 (Ultralytics), pretrained on COCO", 0),
            ("Filtered to the 'person' class only (class 0)", 0),
            ("Confidence threshold = 0.80 (high precision)", 0),
            ("Per frame we record:", 0),
            ("person_count", 1),
            ("has_three_persons flag", 1),
            ("max / mean confidence", 1),
            ("Right: all 3 persons detected at each event (conf 0.86-0.94)", 0),
        ],
        Inches(0.6), Inches(1.5), Inches(6.5), Inches(5.5), 18,
    )
    set_notes(
        s,
        "YOLO is run per frame, restricted to people, at a strict 0.80 confidence so we "
        "trust the counts. The annotated frames confirm clean 3-person detections.",
    )

    # 9. Detection Results
    s = content_slide(prs, "Detection Results")
    img(s, "person_count_timeline.png", Inches(0.5), Inches(1.5), width=Inches(12.3))
    add_bullets(
        s,
        [
            ("Three clear spikes to exactly 3 persons (shaded) = the target scene", 0),
            ("333 frames flagged has_three_persons = 1", 0),
            ("Noisy 1-2 person detections between 38-50s are non-target frames", 0),
        ],
        Inches(0.6), Inches(5.5), Inches(12.0), Inches(1.7), 17,
    )
    set_notes(
        s,
        "This graph is the bridge from vision to time series. The y-axis is detected "
        "person count over time. The three shaded spikes to 3 are our events; the dashed "
        "line marks the target count of 3.",
    )

    # 10. Detection -> Time Series
    s = content_slide(prs, "From Detection to Time Series")
    img(s, "binary_timeline.png", Inches(0.5), Inches(1.5), width=Inches(12.3))
    add_bullets(
        s,
        [
            ("Collapse person_count into a binary signal: has_three_persons", 0),
            ("This 0/1 series over time is what we model and forecast", 0),
            ("Events also summarized in detection_events.csv (start, duration, peak)", 0),
        ],
        Inches(0.6), Inches(5.3), Inches(12.0), Inches(1.9), 17,
    )
    set_notes(
        s,
        "We reduce the detection output to a clean binary indicator of the target scene. "
        "That indicator, indexed by time, is the time series.",
    )

    # 11. Stationarity & Decomposition
    s = content_slide(prs, "Stationarity & Decomposition")
    img(s, "seasonal_decomposition.png", Inches(6.7), Inches(1.4), height=Inches(5.8))
    add_bullets(
        s,
        [
            ("ADF test on residuals: p ~ 1e-20 -> series is stationary", 0),
            ("Stationarity is required for ARIMA-style modeling", 0),
            ("seasonal_decompose splits the signal into:", 0),
            ("Trend - slow drift", 1),
            ("Seasonal - the repeating ~17s pattern", 1),
            ("Residual - what's left to model", 1),
            ("The seasonal component captures the recurrence directly", 0),
        ],
        Inches(0.6), Inches(1.5), Inches(5.9), Inches(5.5), 18,
    )
    set_notes(
        s,
        "Decomposition separates the repeating pattern (seasonal) from trend and noise. "
        "The ADF test confirms the residuals are stationary, satisfying ARIMA's assumption.",
    )

    # 12. Model Selection
    s = content_slide(prs, "Model Selection: ACF / PACF -> ARIMA")
    img(s, "acf_pacf.png", Inches(6.7), Inches(1.4), height=Inches(5.7))
    add_bullets(
        s,
        [
            ("ACF and PACF guide ARIMA order selection", 0),
            ("ACF - how many MA terms (q)", 1),
            ("PACF - how many AR terms (p)", 1),
            ("Chosen model: ARIMA(16, 1, 1)", 0),
            ("p=16 captures the periodic structure", 1),
            ("d=1 differencing for stationarity", 1),
            ("q=1 short-term noise", 1),
        ],
        Inches(0.6), Inches(1.5), Inches(5.9), Inches(5.5), 18,
    )
    set_notes(
        s,
        "ACF/PACF plots are the standard diagnostic for choosing ARIMA orders. The high "
        "AR order reflects the strong periodicity of the recurring scene.",
    )

    # 13. Forecast Results
    s = content_slide(prs, "Forecast Results")
    img(s, "arima_forecast.png", Inches(0.5), Inches(1.45), width=Inches(8.3))
    img(s, "event_cadence.png", Inches(0.5), Inches(5.0), width=Inches(8.3))
    add_bullets(
        s,
        [
            ("ARIMA fit RMSE = 0.057 (low error)", 0),
            ("Fitted values track the actual residual signal closely", 0),
            ("Detected events: 16.0s, 34.0s, 50.7s", 0),
            ("Intervals: +18.0s, +16.7s", 0),
            ("Matches the expected ~17s cadence", 0),
        ],
        Inches(9.1), Inches(1.6), Inches(4.0), Inches(5.0), 17,
    )
    set_notes(
        s,
        "Top: ARIMA fitted vs actual residuals with a forward forecast; RMSE is 0.057. "
        "Bottom: the measured event cadence, ~17 seconds, which is what the model learns.",
    )

    # 14. Use Case in Practice
    s = content_slide(prs, "Use Case in Practice")
    add_bullets(
        s,
        [
            ("Deploy detection on a live security feed instead of a saved file", 0),
            ("Stream frames -> YOLO -> rolling person_count -> event log", 0),
            ("Fit/update the forecast online as events accumulate", 0),
            ("Outputs that matter operationally:", 0),
            ("'Next gathering predicted at ~T+17s' -> pre-alert staff", 1),
            ("Deviation from cadence -> anomaly flag (event missed or early)", 1),
            ("Same code path; only the source and cadence change", 0),
        ],
        Inches(0.6), Inches(1.5), Inches(12.0), Inches(5.0), 19,
    )
    set_notes(
        s,
        "Explain how the offline pipeline becomes a real-time system: swap the file for a "
        "camera stream, keep a rolling event log, and forecast continuously. Deviations "
        "from the learned cadence become anomaly signals.",
    )

    # 15. Limitations & Future Work
    s = content_slide(prs, "Limitations & Future Work")
    add_bullets(
        s,
        [
            ("Only ~3 event cycles -> limited data for a robust forecast", 0),
            ("Detection uses a generic COCO 'person' class, not a custom target", 0),
            ("Confidence threshold (0.80) is sensitive in dark scenes", 0),
            ("Future work:", 0),
            ("Fine-tune YOLO on the specific target for higher recall", 1),
            ("Collect longer footage for more cycles", 1),
            ("Compare ARIMA with SARIMA / Prophet / simple interval models", 1),
            ("Add real-time streaming + alerting", 1),
        ],
        Inches(0.6), Inches(1.5), Inches(12.0), Inches(5.0), 19,
    )
    set_notes(
        s,
        "Be honest about scope: three cycles is small, and a generic detector limits "
        "precision. Outline concrete next steps for a production-grade version.",
    )

    # 16. Conclusion
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(s, DARK)
    add_accent_bar(s)
    add_textbox(
        s, "Conclusion", Inches(0.6), Inches(0.6), Inches(12.0), Inches(0.9), 32,
        bold=True, color=WHITE,
    )
    add_bullets_dark(
        s,
        [
            "Built an end-to-end detect -> log -> forecast pipeline",
            "YOLO reliably detects the 3-person scene (conf 0.86-0.94)",
            "Time-series model captures the ~17s recurrence (RMSE 0.057)",
            "Directly maps to security/surveillance event anticipation",
        ],
    )
    add_textbox(
        s, f"Repository: {REPO_URL}",
        Inches(0.6), Inches(6.6), Inches(12.0), Inches(0.6), 16,
        color=RGBColor(0x8A, 0x9B, 0xB5),
    )
    set_notes(
        s,
        "Recap the three pillars - detection, signal construction, forecasting - and "
        "restate the security use case. Point to the repo for code and reproduction.",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    print(f"Saved deck with {len(prs.slides._sldIdLst)} slides -> {OUTPUT.relative_to(PROJECT_ROOT)}")


def add_bullets_dark(slide, bullets) -> None:
    box = slide.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(11.5), Inches(4.0))
    tf = box.text_frame
    tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(14)
        run = p.add_run()
        run.text = "- " + text
        run.font.size = Pt(22)
        run.font.color.rgb = RGBColor(0xEA, 0xEF, 0xF7)
        run.font.name = "Calibri"


if __name__ == "__main__":
    build()
