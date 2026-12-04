"""Web API for the pneumonia classifier (MIAI 504 course project, part 2).

POST /predict  (multipart form, field "file": a chest X-ray image) -> JSON with the probability of PNEUMONIA.
GET  /         the upload page.
GET  /health   used by Docker / the hosting service.

The preprocessing is the one of the notebook (central square crop -> 224 x 224 RGB -> ImageNet normalization),
and the model is the ResNet50 of section 4.5 (new head: Dropout -> Linear(2048, 1), sigmoid output).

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
MODEL_NAME = os.environ.get("MODEL_NAME", "part2_resnet50_tuned_aug")
IMG_SIZE = 224
THRESHOLD = 0.5                      # probability >= 0.5 means PNEUMONIA (same as the notebook)
MAX_BYTES = 10 * 1024 * 1024         # 10 MB per upload
Image.MAX_IMAGE_PIXELS = 50_000_000  # refuse huge images (decompression bombs)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

DISCLAIMER = ("Course project (MIAI 504). This is not a medical tool: its output is not a diagnosis. "
              "On the test set of the project the model was wrong on about 8% of the images, "
              "mostly normal X-rays predicted as pneumonia.")


def find_weights():
    candidates = [os.environ.get("MODEL_PATH"),
                  BASE_DIR / "models" / f"{MODEL_NAME}.pt",
                  BASE_DIR.parent / "results" / "models" / f"{MODEL_NAME}.pt"]
    for path in candidates:
        if path and Path(path).is_file():
            return Path(path)
    raise RuntimeError(f"weights of {MODEL_NAME} not found: put {MODEL_NAME}.pt in app/models/ or set MODEL_PATH")


def build_model(path):
    m = resnet50(weights=None)                                           # the pretrained weights are inside the file
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 1))
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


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


@asynccontextmanager
async def lifespan(app):
    app.state.weights = find_weights()
    app.state.model = build_model(app.state.weights)
    yield


app = FastAPI(title="Pneumonia detection from chest X-rays (course project)", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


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

    with torch.no_grad():
        prob = torch.sigmoid(app.state.model(preprocess(img)).squeeze()).item()

    return {
        "probability_pneumonia": round(prob, 4),
        "label": "PNEUMONIA" if prob >= THRESHOLD else "NORMAL",
        "threshold": THRESHOLD,
        "model": MODEL_NAME,
        "disclaimer": DISCLAIMER,
    }
