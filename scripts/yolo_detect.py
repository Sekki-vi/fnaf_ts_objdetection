# For batch CSV generation over all frames, use scripts/build_detection_csv.py
from pathlib import Path
import matplotlib.pyplot as plt
from ultralytics import YOLO
model = YOLO("yolo11n.pt")

def detect_and_show(image_path, conf=0.25):
    """Run YOLO on an image and display the annotated result."""
    result = model(image_path, conf=conf, verbose=False)[0]

    annotated = result.plot()  # BGR numpy array with boxes drawn
    annotated = annotated[:, :, ::-1]  # BGR -> RGB for matplotlib

    plt.figure(figsize=(10, 8))
    plt.imshow(annotated)
    plt.axis("off")
    plt.title(f"{Path(image_path).name} — {len(result.boxes)} objects (conf ≥ {conf})")
    plt.show()
    return result

# Video file:
model.predict(
    source="/Users/kenyonjones/Documents/Things that were on my desktop/Cursor/fnaf_ts_objdetection/data/processed/trimmed_0-56s_cropped.mp4",
    conf=0.25,
    #classes=[0],   # person only
    show=True,
    save=True,
)