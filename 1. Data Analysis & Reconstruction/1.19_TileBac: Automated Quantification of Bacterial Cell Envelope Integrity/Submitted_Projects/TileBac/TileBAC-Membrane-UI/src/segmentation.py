"""Local TileBac inference. No image is sent to a remote service."""
import io
import os
from threading import Lock

import cv2
import numpy as np
from PIL import Image
from PIL.Image import open as open_image
from download_model import WEIGHTS, verified

lock = Lock()


def decode(data):
    if len(data) > 16 * 1024**2:
        raise ValueError("Choose an image smaller than 16 MB.")
    with open_image(io.BytesIO(data), formats=["PNG", "JPEG", "TIFF"]) as img:
        if img.format not in {"PNG", "JPEG", "TIFF"} or getattr(img, "n_frames", 1) != 1:
            raise ValueError("Select one PNG, JPEG or single-frame TIFF.")
        if img.size not in {(1024, 1024), (2048, 2048)} or img.mode not in ("L", "RGB"):
            raise ValueError("Use an 8-bit grayscale or RGB TileBac tile, 1024 or 2048 px square.")
    buf = np.frombuffer(data, np.uint8)
    color = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if color is None or gray is None:
        raise ValueError("The image could not be decoded.")
    if gray.shape[0] == 2048:
        color, gray = [cv2.resize(x, (1024, 1024), interpolation=cv2.INTER_AREA)
                       for x in (color, gray)]
    return color, gray


def load_model():
    if not verified(WEIGHTS):
        raise ValueError("Missing or unexpected weights. Run python download_model.py.")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(WEIGHTS.parent.parent / ".cache"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import YOLO
    return YOLO(str(WEIGHTS))


def segment(model, image):
    with lock:
        res = model.predict(source=image, imgsz=1024, conf=0.25, retina_masks=False,
                            device="cpu", verbose=False, save=False)[0]
    masks = np.zeros((2, *image.shape[:2]), dtype=np.uint8)
    if res.masks is not None:
        for mask, label in zip(res.masks.data.cpu().numpy(), res.boxes.cls.int().tolist()):
            if label in (0, 1):
                masks[label] |= cv2.resize(mask, image.shape[1::-1],
                                           interpolation=cv2.INTER_NEAREST) > 0.5
    return masks
