"""Checks the web app with the REAL weights: the probabilities returned by /predict (one per model) must be the same
as the ones saved by the notebooks in results/<model>_test_predictions.csv (same images, same models): the CNN of part 1
and the two ResNet50 of part 2.

Run from the project folder, with the venv active:
    python app/check_app.py
(needs the three weight files in app/models/ or results/models/, and the dataset in data/chest_xray)
"""
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import main  # noqa: E402

preds = {m["name"]: pd.read_csv(ROOT / "results" / f"{m['name']}_test_predictions.csv") for m in main.MODELS}
first = preds[main.MODELS[0]["name"]]
sample = pd.concat([first[first["y_true"] == 0].head(5), first[first["y_true"] == 1].head(5)])   # 5 normal + 5 pneumonia

worst, seen = 0.0, set()
with TestClient(main.app) as client:
    for _, row in sample.iterrows():
        with open(ROOT / "data" / "chest_xray" / row["filepath"], "rb") as f:
            out = client.post("/predict", files={"file": (Path(row["filepath"]).name, f, "image/jpeg")}).json()
        for r in out["results"]:
            ref = preds[r["model"]].set_index("filepath").loc[row["filepath"], "y_prob"]
            diff = abs(r["probability_pneumonia"] - ref)
            worst, seen = max(worst, diff), seen | {r["model"]}
            print(f"{row['filepath']:42s} {r['id']:9s} notebook {ref:.4f} | app {r['probability_pneumonia']:.4f} | {r['label']}")

print(f"\nmodels checked: {sorted(seen)}")
print(f"largest difference: {worst:.4f}")
ok = worst < 0.005 and len(seen) == len(main.MODELS)
print("OK: the app gives the same results as the notebook" if ok else "PROBLEM: the app and the notebook differ (or a model is missing)")
