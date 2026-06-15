import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(PROJECT_ROOT / "data/processed/frame_detections.csv")

plt.figure()
plt.plot(df.has_three_persons)
plt.show()