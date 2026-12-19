"""One ordinary input and a screenshot of the private operator display."""
from PIL import ImageGrab

def capture():
    return ImageGrab.grab(xdisplay=__import__('os').environ['DISPLAY']).convert("RGB")
