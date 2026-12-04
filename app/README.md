# Pneumonia classifier: web interface (MIAI 504)

A small web app around the three models of the project. You upload a chest X-ray and it shows the probability of
pneumonia given by each model, side by side, with its test accuracy, and whether the models agree:

- part 1: the CNN from scratch (`part1_cnn_a_shape_weights`, 150 px gray)
- part 2: ResNet50 transfer learning (`part2_resnet50_tuned`, 224 px RGB)
- part 2 with the acquisition augmentation (`part2_resnet50_tuned_aug`)

**This is a course project, not a medical tool.** The result is not a diagnosis. On the test set of the project the
models were wrong on about 20% (part 1), 15% (part 2) and 8% (part 2 augmented) of the images, mostly normal X-rays
predicted as pneumonia.

## Files

| File | What |
|---|---|
| `main.py` | the API (FastAPI): `GET /` page, `POST /predict`, `GET /health` |
| `static/index.html` | the upload page (no external libraries, English and Arabic, light and dark) |
| `models/` | the weights of the three models: `part1_cnn_a_shape_weights.pt` (about 7 MB) and the two `part2_*.pt` (about 94 MB each). In git through Git LFS (see `.gitattributes` at the root) |
| `Dockerfile`, `requirements.txt` | the image (CPU only) |
| `check_app.py` | checks that the app gives the same probabilities as the notebooks |

The preprocessing is the one of each notebook. Part 2: central square crop, 224 x 224 RGB, ImageNet normalization.
Part 1: central square crop, 150 x 150 gray, z-score with the mean / std of the training set.
If a weights file is missing the app starts with the others (the page shows one card per model found).
`POST /predict` returns a `results` list with one entry per model, and `agree`.
It also returns `warnings`: simple checks (colour image, very small, very dark, very bright) that tell the page the upload does not look like a chest X-ray. The page then shows a warning and fades the results. These simple checks alone are not an X-ray detector: a gray photo of something else passes.

### Detector of "far from the X-rays" (`make_ood_stats.py`)

Run it once from the project folder with the venv active (needs the dataset and the weights, a few minutes):
```
python app\make_ood_stats.py
```
It writes `app/models/ood_stats.npz` (small, commit it). The app then also compares the 2048 internal numbers that the
ResNet50 computes for the upload with those of the training images, and adds the warning `features` when the upload is
far from all of them (a towel, a face, a drawing). The threshold keeps 99.5% of the real images of the dataset (train,
validation and test). The script prints how many real images exceed it and tests a few fake images, so read its output.
Without the file the app works as before, with the simple checks only. This is still a statistical test: it can miss an
unusual non-X-ray and it can flag a real X-ray from a new source.

## Run it without Docker (venv of the project)

```
.\.venv\Scripts\Activate.ps1
pip install -r app\requirements.txt
cd app
uvicorn main:app --port 8000
```
Open http://localhost:8000. The weights are searched in `app/models/` and then in `results/models/`.

## Check it against the notebooks

From the project folder, with the venv active:
```
python app\check_app.py
```
It sends 10 test images and compares the three models with the probabilities saved by the notebooks. It must print `OK`.

## Run it with Docker

```
cd app
docker build -t pneumonia-app .
docker run --rm -p 8000:8000 pneumonia-app
```

## Deploy

The image reads the port from `$PORT`, so it works on Hugging Face Spaces (Docker), Render, Fly.io or Railway.
The weights (about 200 MB in total) are in git through Git LFS (`app/models/*.pt`).
Use the CPU plan: the app predicts one image at a time and needs about 1.5 GB of memory with the three models.
Do not put the dataset in the repository.

## What the app does with your image

It is read in memory, resized, given to the models and thrown away. Nothing is saved on disk or logged.
