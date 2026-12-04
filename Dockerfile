# Environment for the notebooks (part 1 and part 2): Jupyter + the exact library versions of requirements.txt.
#
# Build (GPU, default):   docker build -t pneumonia-nb .
# Build (CPU only):       docker build -t pneumonia-nb --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
#
# Run (GPU needs the NVIDIA Container Toolkit / Docker Desktop with WSL2):
#   docker run --rm --gpus all -p 8888:8888 -v "%cd%":/workspace pneumonia-nb
# Run (CPU):
#   docker run --rm -p 8888:8888 -v "%cd%":/workspace pneumonia-nb
# Then open the http://127.0.0.1:8888/?token=... link printed in the terminal.
FROM python:3.14-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

# torch first, from the right index, then the rest (same order as README.txt)
COPY requirements.txt .
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url ${TORCH_INDEX} \
 && pip install -r requirements.txt

# the project folder is mounted at /workspace when running, so data/, results/ and the
# notebooks stay on your computer and not inside the container
EXPOSE 8888
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
