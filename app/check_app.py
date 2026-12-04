"""Checks the web app with the REAL weights: the probabilities returned by /predict must be the same as the ones
saved by the notebook in results/part2_resnet50_tuned_aug_test_predictions.csv (same images, same model).

Run from the project folder, with the venv active:
    python app/check_app.py
(needs the weights in app/models/ or results/models/, and the dataset in data/chest_xray)
"""
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import main  # noqa: E402

pred = pd.read_csv(ROOT / "results" / f"{main.MODEL_NAME}_test_predictions.csv")
sample = pd.concat([pred[pred["y_true"] == 0].head(5), pred[pred["y_true"] == 1].head(5)])   # 5 normal + 5 pneumonia

worst = 0.0
with TestClient(main.app) as client:
    for _, row in sample.iterrows():
        with open(ROOT / "data" / "chest_xray" / row["filepath"], "rb") as f:
            out = client.post("/predict", files={"file": (Path(row["filepath"]).name, f, "image/jpeg")}).json()
        diff = abs(out["probability_pneumonia"] - row["y_prob"])
        worst = max(worst, diff)
        print(f"{row['filepath']:45s} notebook {row['y_prob']:.4f} | app {out['probability_pneumonia']:.4f} | {out['label']}")

print(f"\nlargest difference: {worst:.4f}")
print("OK: the app gives the same results as the notebook" if worst < 0.005 else "PROBLEM: the app and the notebook differ")
