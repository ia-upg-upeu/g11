"""Colour histogram used by the classic reference (requires numpy and Pillow)."""
import numpy as np
from PIL import Image

BINS = (16, 4, 4)  # hue, saturation, value


def color_histogram(path):
    """path: file path or binary file object."""
    with Image.open(path) as im:
        hsv = np.asarray(im.convert("RGB").resize((256, 256)).convert("HSV")).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=BINS, range=((0, 256),) * 3)
    hist = hist.flatten()
    return np.sqrt(hist / hist.sum())
