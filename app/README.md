# Pneumonia classifier: web interface (MIAI 504, part 2)

A small web app around the ResNet50 of the notebook. You upload a chest X-ray and it returns the probability of pneumonia.

**This is a course project, not a medical tool.** The result is not a diagnosis. On the test set of the project the model
was wrong on about 8% of the images, mostly normal X-rays predicted as pneumonia.

## Files

| File | What |
|---|---|
| `main.py` | the API (FastAPI): `GET /` page, `POST /predict`, `GET /health` |
| `static/index.html` | the upload page (no external libraries) |
| `models/` | the weights (`part2_resnet50_tuned_aug.pt`, about 94 MB). In git through Git LFS (see `.gitattributes` at the root) |
| `Dockerfile`, `requirements.txt` | the image (CPU only) |
| `check_app.py` | checks that the app gives the same probabilities as the notebook |

The preprocessing is the one of the notebook: central square crop, 224 x 224 RGB, ImageNet normalization. The model is
`part2_resnet50_tuned_aug` by default (`MODEL_NAME=part2_resnet50_tuned` selects the official one).

## Run it without Docker (venv of the project)

```
.\.venv\Scripts\Activate.ps1
pip install -r app\requirements.txt
cd app
uvicorn main:app --port 8000
```
Open http://localhost:8000. The weights are searched in `app/models/` and then in `results/models/`.

## Check it against the notebook

From the project folder, with the venv active:
```
python app\check_app.py
```
It sends 10 test images and compares with the probabilities saved by the notebook. It must print `OK`.

## Run it with Docker

```
cd app
docker build -t pneumonia-app .
docker run --rm -p 8000:8000 pneumonia-app
```

## Deploy

The image reads the port from `$PORT`, so it works on Hugging Face Spaces (Docker), Render, Fly.io or Railway.
The weights (94 MB) are in git through Git LFS (`app/models/*.pt`).
Use the CPU plan: the app predicts one image at a time and needs about 1 GB of memory.
Do not put the dataset in the repository.

## What the app does with your image

It is read in memory, resized, given to the model and thrown away. Nothing is saved on disk or logged.
