# FRAME — CPU-only, self-contained reproducible image.
#
#   docker build -t frame .
#   docker run --rm frame            # runs the smoke test
#   docker run --rm -it frame bash   # interactive shell
#
# Pin to linux/amd64: some pinned deps (e.g. gudhi==3.8.0) publish no arm64
# wheels for Python 3.9. On Apple Silicon this runs under emulation.
FROM --platform=linux/amd64 python:3.9-slim

# --- System dependencies -----------------------------------------------------
#   tesseract-ocr           : OCR engine used by pytesseract
#   libgl1 / libglib2.0-0   : runtime libs for opencv-python
#   git                     : required to pip-install OpenAI CLIP from source
#   build-essential         : building any wheels without prebuilt binaries
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libgl1 \
        libglib2.0-0 \
        git \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Python dependencies -----------------------------------------------------
# Install CPU-only torch/torchvision FIRST so the pins in requirements.txt are
# already satisfied and pip does not pull the default CUDA builds.
RUN pip install --no-cache-dir \
        torch==2.0.1 torchvision==0.15.2 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Pre-bake model weights so runtime needs no network ----------------------
# Downloads CLIP ViT-B/32 and bert-base-uncased into the image cache.
RUN python -c "import clip; clip.load('ViT-B/32', device='cpu')" && \
    python -c "from transformers import BertModel, BertTokenizer; \
BertTokenizer.from_pretrained('bert-base-uncased'); \
BertModel.from_pretrained('bert-base-uncased')"

# --- Application + data (baked in for a self-contained artifact) --------------
COPY . .

# Default: run the end-to-end smoke test on the bundled screenshots.
CMD ["bash", "run_all.sh"]
