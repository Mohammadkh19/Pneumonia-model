# Web app image (CPU only: the app predicts one image at a time, no GPU needed).
#
# 1. put the weights in app/models/ (see README.md), then from the app/ folder:
#      docker build -t pneumonia-app .
#      docker run --rm -p 8000:8000 pneumonia-app
# 2. open http://localhost:8000
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# torch first, CPU build (about 200 MB instead of 2.7 GB for the CUDA build), then the web libraries
COPY requirements.txt .
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

RUN useradd --create-home appuser
COPY --chown=appuser main.py ./
COPY --chown=appuser static ./static
COPY --chown=appuser models ./models
USER appuser

# hosting services give the port in $PORT
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/health')"
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
