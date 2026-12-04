"""Web API for the pneumonia classifier (MIAI 504 course project, part 2).

POST /predict  (multipart form, field "file": a chest X-ray image) -> JSON with the probability of PNEUMONIA given by
               each of the three models of the project: the CNN from scratch of part 1 and the two ResNet50 of part 2
               (the official one and the one with acquisition augmentation).
GET  /         the upload page.
GET  /health   used by Docker / the hosting service.

The preprocessing is the one of the notebooks. Part 2: central square crop -> 224 x 224 RGB -> ImageNet normalization,
ResNet50 with a new head (Dropout -> Linear(2048, 1), sigmoid output). Part 1: central square crop -> 150 x 150 gray ->
z-score with the mean / std of the training set, CNN with 4 convolution blocks (sigmoid output).

This is a course project, NOT a medical tool.
"""
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision.models import resnet50

BASE_DIR = Path(__file__).resolve().parent
# the three models, with the test accuracy saved by the notebooks (results/*_test_metrics.json)
MODELS = [
    {"id": "part1", "kind": "cnn", "name": "part1_cnn_a_shape_weights", "test_accuracy": 0.79647},
    {"id": "official", "kind": "resnet", "name": "part2_resnet50_tuned", "test_accuracy": 0.84615},
    {"id": "augmented", "kind": "resnet", "name": "part2_resnet50_tuned_aug", "test_accuracy": 0.92147},
]
P1_SIZE = 150                        # part 1: 150 x 150, 1 gray channel
P1_MEAN, P1_STD = 0.5716, 0.1762     # mean / std of the training set (part 1 notebook, section 3.3)
IMG_SIZE = 224
THRESHOLD = 0.5                      # probability >= 0.5 means PNEUMONIA (same as the notebook)
MAX_BYTES = 10 * 1024 * 1024         # 10 MB per upload
Image.MAX_IMAGE_PIXELS = 50_000_000  # refuse huge images (decompression bombs)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

DISCLAIMER = ("Course project (MIAI 504). This is not a medical tool: its output is not a diagnosis. "
              "On the test set of the project the models were wrong on about 20% (part 1), 15% (part 2) and 8% "
              "(part 2 augmented) of the images, mostly normal X-rays predicted as pneumonia.")


def find_weights(name):
    """Weights of one model: app/models/<name>.pt, then results/models/<name>.pt. None if missing."""
    candidates = [BASE_DIR / "models" / f"{name}.pt",
                  BASE_DIR.parent / "results" / "models" / f"{name}.pt"]
    for path in candidates:
        if path.is_file():
            return path
    return None


class CNN(nn.Module):
    """CNN of part 1 (same code as the notebook): 4 blocks of conv 3x3 -> batch norm -> ReLU -> max pool, then
    flatten -> dropout -> dense 64 -> ReLU -> dropout -> 1 output. Final model: filters 32-64-128-256, dropout 0.3."""

    def __init__(self, filters=(32, 64, 128, 256), dropout=0.3, dense_units=64):
        super().__init__()
        blocks, in_ch = [], 1
        for f in filters:
            blocks += [nn.Conv2d(in_ch, f, kernel_size=3, padding=1), nn.BatchNorm2d(f), nn.ReLU(), nn.MaxPool2d(2)]
            in_ch = f
        self.features = nn.Sequential(*blocks)
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, P1_SIZE, P1_SIZE)).numel()
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(n_flat, dense_units), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(dense_units, 1))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(path, kind="resnet"):
    if kind == "cnn":
        m = CNN()
        m.load_state_dict(torch.load(path, map_location="cpu"))
        return m.eval()
    m = resnet50(weights=None)                                           # the pretrained weights are inside the file
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 1))
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def resnet_features(net, x):
    """The 2048 numbers before the last layer (same steps as the forward of torchvision's ResNet)."""
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    x = net.layer4(net.layer3(net.layer2(net.layer1(x))))
    return torch.flatten(net.avgpool(x), 1)


def load_ood_stats():
    """Statistics made by make_ood_stats.py (None if the file is not there: only the simple checks are used)."""
    for path in (BASE_DIR / "models" / "ood_stats.npz", BASE_DIR / "ood_stats.npz"):
        if path.is_file():
            d = np.load(path)
            return {"model": str(d["model"]), "mean": d["mean"], "components": d["components"],
                    "eig": d["eig"], "threshold": float(d["threshold"])}
    return None


def ood_score(stats, feat):
    """Mahalanobis distance (divided by the number of directions) of the features from the training images."""
    z = (feat.numpy()[0] - stats["mean"]) @ stats["components"].T
    return float(((z ** 2) / stats["eig"]).sum() / len(stats["eig"]))


def check_image(img):
    """Cheap checks that the upload looks like a chest X-ray of the dataset. Returns a list of reasons (empty = looks fine).
    Limits come from the exploration of the dataset in the part 1 notebook: smallest side 127 px, mean brightness
    between 0.23 and 0.87, X-rays are gray. It cannot catch everything (a gray photo of another body part passes)."""
    reasons = []
    if min(img.size) < 100:
        reasons.append("small")
    thumb = img.convert("RGB")
    thumb.thumbnail((256, 256))
    rgb = np.asarray(thumb, dtype=np.float32)
    if (rgb.max(axis=2) - rgb.min(axis=2)).mean() > 15:           # mean colour spread, 0 for a gray image
        reasons.append("color")
    brightness = rgb.mean() / 255.0
    if brightness < 0.20:
        reasons.append("dark")
    elif brightness > 0.85:
        reasons.append("bright")
    return reasons


def center_square(img):
    """Keeps the central square of the image (same function as the notebook)."""
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def preprocess(img):
    """PIL image -> normalized tensor (1, 3, 224, 224), same steps as load_images() + to_tensor() of the notebook."""
    img = center_square(img.convert("RGB")).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def preprocess_part1(img):
    """PIL image -> normalized tensor (1, 1, 150, 150): central crop, gray, 0-1, z-score (to_tensor() of part 1)."""
    img = center_square(img.convert("L")).resize((P1_SIZE, P1_SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.array(img, dtype=np.uint8)).float().view(1, 1, P1_SIZE, P1_SIZE) / 255.0
    return (x - P1_MEAN) / P1_STD


@asynccontextmanager
async def lifespan(app):
    app.state.models = []
    for spec in MODELS:
        path = find_weights(spec["name"])
        if path is None:
            print(f"warning: weights of {spec['name']} not found, this model is skipped")
            continue
        app.state.models.append({**spec, "net": build_model(path, spec["kind"])})
    app.state.ood = load_ood_stats()
    if not app.state.models:
        raise RuntimeError("no weights found: put the .pt files of part 2 in app/models/ (see README.md)")
    yield


app = FastAPI(title="Pneumonia detection from chest X-rays (course project)", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "models": [m["name"] for m in app.state.models]}


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="The file is too big (maximum 10 MB).")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="This file is not a readable image (use a JPEG or PNG).")

    inputs = {"resnet": preprocess(img), "cnn": preprocess_part1(img)}
    results, warnings, ood = [], check_image(img), None
    with torch.no_grad():
        for m in app.state.models:
            if m["kind"] == "resnet":
                feat = resnet_features(m["net"], inputs["resnet"])
                logit = m["net"].fc(feat)
                if app.state.ood and app.state.ood["model"] == m["name"]:
                    ood = ood_score(app.state.ood, feat)
                    if ood > app.state.ood["threshold"]:
                        warnings.append("features")
            else:
                logit = m["net"](inputs["cnn"])
            prob = torch.sigmoid(logit.squeeze()).item()
            results.append({
                "id": m["id"],
                "model": m["name"],
                "probability_pneumonia": round(prob, 4),
                "label": "PNEUMONIA" if prob >= THRESHOLD else "NORMAL",
                "test_accuracy": m["test_accuracy"],
            })

    return {
        "results": results,
        "agree": len({r["label"] for r in results}) == 1,
        "warnings": warnings,
        "ood_score": None if ood is None else round(ood, 2),
        "threshold": THRESHOLD,
        "disclaimer": DISCLAIMER,
    }
