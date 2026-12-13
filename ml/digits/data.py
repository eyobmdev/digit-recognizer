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


def load_mnist():
    X_train = read_images("train-images.idx3-ubyte")
    y_train = read_labels("train-labels.idx1-ubyte")
    X_test = read_images("t10k-images.idx3-ubyte")
    y_test = read_labels("t10k-labels.idx1-ubyte")
    return X_train, y_train, X_test, y_test


def split_val(X, y, frac=0.1, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_val = int(len(X) * frac)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def to_float(X):
    return X.astype(np.float32) / 255.0

def flatten(X):
    return X.reshape(len(X), -1)

def add_channel(X):
    return X[..., np.newaxis]


def batches(X, y, batch_size, rng):
    idx = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        b = idx[start:start + batch_size]
        yield X[b], y[b]