import os
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "mnist")


def read_images(filename):
    path = os.path.join(DATA_DIR, filename)
    with open(path, "rb") as f:
        raw = f.read()
    magic, n, rows, cols = np.frombuffer(raw, dtype=">i4", count=4)
    if magic != 2051:
        raise ValueError("not an images file")
    pixels = np.frombuffer(raw, dtype=np.uint8, offset=16)
    return pixels.reshape(n, rows, cols)


def read_labels(filename):
    path = os.path.join(DATA_DIR, filename)
    with open(path, "rb") as f:
        raw = f.read()
    magic, n = np.frombuffer(raw, dtype=">i4", count=2)
    if magic != 2049:
        raise ValueError("not a labels file")
    return np.frombuffer(raw, dtype=np.uint8, offset=8)