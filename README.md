# Pneumonia detection from chest X-rays (MIAI 504, project 13)

By Mohammad Khashab and Ali Rhayem.

- **Submission files are in `Submission/`**: the presentation, the 2 notebooks (they run on Google Colab and download the dataset by themselves) and the text file with the students.
- Notebook 1: CNN from scratch (`Submission/Notebook_1_CNN_from_scratch.ipynb`), by Ali Rhayem
- Notebook 2: transfer learning with ResNet50 (`Submission/Notebook_2_Fine_tuning_ResNet50.ipynb`), by Mohammad Khashab
- Extra: a web page that runs the three models side by side: part 1, part 2 and part 2 with augmentation (`app/`)

This is a course project, not a medical tool.

## For the reviewer: what to look at

You do not need to install or run anything to read the work: GitHub shows the notebooks with their outputs.

1. **`Submission/`**: `Presentation_Pneumonia_Detection.pptx` (start here), `Notebook_1_CNN_from_scratch.ipynb`, `Notebook_2_Fine_tuning_ResNet50.ipynb` and `Project_Info.txt`. Every code cell has a text that explains it, and the notebooks show their outputs. To run them: open each notebook in Google Colab (Runtime > T4 GPU > Run all); nothing has to be uploaded, the dataset is downloaded by the code.
2. `results/`: metrics and predictions of each model on the test set (624 images).
3. `app/`: the web page that runs the three models on one image, side by side (see "Test 1" below to run it).
4. The versions of the two notebooks that were run on our own computers (they produced `results/` and the weights of the app) are `part1_cnn_from_scratch.ipynb` (with `part1_summary.md`) and `part2_transfer_learning.ipynb`.

Test set results (the same 624 images for the three models):

| Model | Accuracy | Recall | Specificity | AUC |
|---|---|---|---|---|
| Part 1: CNN from scratch | 79.6% | 97.4% | 50.0% | 0.904 |
| Part 2: ResNet50, transfer learning | 84.6% | 99.5% | 59.8% | 0.955 |
| Part 2: ResNet50 + acquisition augmentation | 92.1% | 99.2% | 80.3% | 0.982 |

Validation accuracy is about 98% for all three, the test set comes from another source: this gap is analysed in the notebooks.

## What is in the repository

| Path | What |
|---|---|
| `Submission/` | the files given to the teacher: presentation, 2 Colab notebooks, text file with the students |
| `part1_*`, `part2_transfer_learning.ipynb` | the notebooks as run on our computers (they produced `results/` and the app weights) |
| `splits/` | the train / val / test split used by both parts (do not change) |
| `results/` | metrics and predictions of both parts |
| `app/` | the web app (FastAPI) and the weights of the three models in `app/models/` |
| `Dockerfile`, `docker-compose.yml` | notebooks and web app in Docker |
| `README.txt` | notes of Part 1 (conventions shared by both parts) |

The dataset (about 2 GB) and the other weights are not in the repository.

## Get the code

Install [Git](https://git-scm.com) (it includes Git LFS) and [Docker Desktop](https://www.docker.com/products/docker-desktop/), then:

```
git lfs install
git clone <URL of the repository>
cd <folder>
```
Check that the weight files in `app/models/` are about 7 MB (part 1) and 94 MB each (part 2). If they are a few lines of text, run `git lfs pull`.

## Test 1: the web page (5 minutes, no dataset needed)

```
docker compose up --build app
```
Open http://localhost:8000, drop a chest X-ray and press "Analyse image". The first build downloads about 1 GB.
Any chest X-ray works (for example some images from the Kaggle dataset below). Stop with Ctrl+C.

Health check: http://localhost:8000/health must show `"status": "ok"`.

## Test 2: the notebooks

Option A, Docker (CPU, slow for training):
```
docker compose --profile notebook up --build notebook
```
Open the `http://127.0.0.1:8888/?token=...` link printed in the terminal.

Option B, your own Python 3.14 (GPU recommended):
```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
jupyter notebook
```
The saved Part 2 weights are in `app/models/`: to run the section that loads them, first copy them to `results/models/`
(`mkdir results\models` then `copy app\models\part2_*.pt results\models\`).
The notebooks download the dataset by themselves into `data/chest_xray` if it is missing
([Kaggle page](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)).
Training the whole of Part 2 takes a long time. To only see the results, run the setup cells, the helpers of section 2
and section 5, which load the saved models.

## Test 3: the web app gives the same numbers as the notebook

With the dataset in `data/` and the venv active:
```
pip install -r app\requirements.txt
python app\check_app.py
```
It must end with `OK`. It needs the three weight files, in `app/models/` or in `results/models/`.

## Results (test set)

See `results/part1_*_test_metrics.json` and `results/part2_*_test_metrics.json`, and the last section of each notebook.
Validation accuracy is about 98% for both parts but the test accuracy is lower, because the test images come from a
different source. This is explained in the notebooks.

## Deploy

See `app/README.md`. The image reads the port from `$PORT`.
