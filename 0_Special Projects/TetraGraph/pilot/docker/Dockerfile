FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy scipy pillow pandas matplotlib scikit-image scikit-learn opencv-python-headless pymupdf pytesseract rapidocr-onnxruntime networkx
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir easyocr open_clip_torch
