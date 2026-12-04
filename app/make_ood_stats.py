"""Builds app/models/ood_stats.npz: the statistics the web app uses to tell that an upload is far from the chest X-rays
of the project (a towel, a face, a drawing...). Run it once, from the project folder, with the venv active:

    python app/make_ood_stats.py

How it works: the images of the training set go through the ResNet50 (the 2048 numbers before the last layer describe
what the network "sees"). We keep the mean and the 64 main directions of these 2048 numbers. For a new image the
app measures how far its numbers are from the training images (Mahalanobis distance in these 64 directions). Images
farther than the threshold get the warning "unlike the X-rays the models were trained on".

The threshold is set so that 99.5% of the real images of the dataset (train, validation AND test, the test images come
from another source) stay under it. It only decides which uploads get a warning, it does not change any prediction.

Needs: the dataset in data/chest_xray, splits/*.csv, and the weights of part2_resnet50_tuned_aug (app/models or
results/models). Takes a few minutes (a minute or two on the GPU).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main  # noqa: E402

MODEL_NAME = "part2_resnet50_tuned_aug"
N_COMPONENTS = 64
KEEP = 0.995          # share of the real images that must stay under the threshold

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(HERE.parent), help="project folder (data/, splits/)")
ap.add_argument("--limit", type=int, default=0, help="use only the first N images of each split (quick test)")
ap.add_argument("--out", default=str(HERE / "models" / "ood_stats.npz"))
args = ap.parse_args()
ROOT = Path(args.root)

weights = main.find_weights(MODEL_NAME)
if weights is None:
    sys.exit(f"weights of {MODEL_NAME} not found in app/models or results/models")
device = "cuda" if torch.cuda.is_available() else "cpu"
net = main.build_model(weights, "resnet").to(device)
print("model:", weights.name, "| device:", device)


def features(df, name):
    out = []
    with torch.no_grad():
        for i in range(0, len(df), 32):
            batch = []
            for fp in df["filepath"].iloc[i:i + 32]:
                with Image.open(ROOT / "data" / "chest_xray" / fp) as im:
                    batch.append(main.preprocess(im)[0])
            x = torch.stack(batch).to(device)
            out.append(main.resnet_features(net, x).cpu().numpy())
            if (i // 32) % 20 == 0:
                print(f"  {name}: {min(i + 32, len(df))} / {len(df)}")
    return np.concatenate(out).astype(np.float64)


sets = {}
for name in ["train", "val", "test"]:
    df = pd.read_csv(ROOT / "splits" / f"{name}.csv")
    if args.limit:
        df = df.head(args.limit)
    sets[name] = features(df, name)

mean = sets["train"].mean(axis=0)
_, s, vt = np.linalg.svd(sets["train"] - mean, full_matrices=False)
k = min(N_COMPONENTS, len(s) - 1)
comps = vt[:k]                                              # (k, 2048)
eig = s[:k] ** 2 / (len(sets["train"]) - 1)                 # variance along each direction


def score(f):
    z = (f - mean) @ comps.T
    return ((z ** 2) / eig).sum(axis=1) / k                 # about 1 for a typical training image


scores = {n: score(f) for n, f in sets.items()}
threshold = float(np.quantile(np.concatenate(list(scores.values())), KEEP))
for n, sc in scores.items():
    print(f"{n:5s}: median {np.median(sc):6.2f} | 99th percentile {np.quantile(sc, .99):7.2f} | above the threshold: {(sc > threshold).mean():.1%}")
print(f"threshold: {threshold:.2f}")

# sanity check with images that are not X-rays (made here): they should be far above the threshold
rng = np.random.default_rng(0)
fake = {
    "colour noise": rng.integers(0, 255, (400, 400, 3)),
    "white": np.full((400, 400, 3), 245),
    "gradient": np.tile(np.linspace(0, 255, 400)[None, :, None], (400, 1, 3)),
    "dark noise": rng.integers(0, 40, (400, 400, 3)),
}
with torch.no_grad():
    for name, arr in fake.items():
        im = Image.fromarray(arr.astype("uint8"))
        f = main.resnet_features(net, main.preprocess(im).to(device)).cpu().numpy().astype(np.float64)
        sc = float(score(f)[0])
        print(f"not an X-ray ({name:12s}): score {sc:8.2f} -> {'warning' if sc > threshold else 'NOT detected'}")

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
np.savez(args.out, model=MODEL_NAME, mean=mean.astype(np.float32), components=comps.astype(np.float32),
         eig=eig.astype(np.float32), threshold=np.float32(threshold))
print("saved", args.out)
