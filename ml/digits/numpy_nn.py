import numpy as np
from digits.data import batches
import os


def init_params(layer_sizes, seed=42):
    rng = np.random.default_rng(seed)
    params = {}

    for i in range(len(layer_sizes) - 1):
        in_size = layer_sizes[i]
        out_size = layer_sizes[i + 1]

        params[f"W{i + 1}"] = rng.standard_normal((in_size, out_size)) * np.sqrt(2 / in_size)

        params[f"b{i + 1}"] = np.zeros(out_size)

    return params


def relu(Z):
    return np.maximum(0, Z)


def relu_grad(Z):
    return (Z > 0).astype(np.float64)


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def cross_entropy(probs, y):
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y)

    correct = probs[np.arange(len(y)), y]
    losses = -np.log(correct + 1e-12)

    return np.mean(losses)


def forward(params, X):
    cache = {"A0": X}
    L = len(params) // 2   

    for l in range(1, L + 1):
        Z = cache[f"A{l - 1}"] @ params[f"W{l}"] + params[f"b{l}"]
        cache[f"Z{l}"] = Z

        if l < L:                 
            cache[f"A{l}"] = relu(Z)

    return cache[f"Z{L}"], cache


def backward(params, cache, probs, y):
    # probs: (N, C)  y: (N,)  ->  grads: dict with the same keys/shapes as params
    N = len(y)
    L = len(params) // 2
    grads = {}

    # Step A: gradient at the output layer
    dZ = probs.copy()
    dZ[np.arange(N), y] -= 1
    dZ /= N

    # Step B: walk from the last layer back to the first
    for l in range(L, 0, -1):
        grads[f"W{l}"] = cache[f"A{l - 1}"].T @ dZ
        grads[f"b{l}"] = dZ.sum(axis=0)

        if l > 1:
            dA_prev = dZ @ params[f"W{l}"].T
            dZ = dA_prev * relu_grad(cache[f"Z{l - 1}"])

    return grads


def compute_loss(params, X, y):
    logits, _ = forward(params, X)
    return cross_entropy(softmax(logits), y)


def loss_and_grads(params, X, y):
    logits, cache = forward(params, X)
    probs = softmax(logits)
    loss = cross_entropy(probs, y)
    grads = backward(params, cache, probs, y)
    return loss, grads


def sgd_step(params, grads, lr):
    for key in params:
        params[key] -= lr * grads[key]


def predict_proba(params, X):
    logits, _ = forward(params, X)
    return softmax(logits)


def predict(params, X):
    return np.argmax(predict_proba(params, X), axis=1)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def train(params, X_tr, y_tr, X_val, y_val, epochs=10, batch_size=64, lr=0.1, seed=42):
    rng = np.random.default_rng(seed)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        batch_losses = []
        for Xb, yb in batches(X_tr, y_tr, batch_size, rng):
            loss, grads = loss_and_grads(params, Xb, yb)
            sgd_step(params, grads, lr)
            batch_losses.append(loss)

        train_loss = np.mean(batch_losses)
        val_loss = compute_loss(params, X_val, y_val)
        val_acc = accuracy(y_val, predict(params, X_val))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"epoch {epoch:2d}  train_loss {train_loss:.4f}  "
              f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}")

    return history


def save(params, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **params)


def load(path):
    data = np.load(path)
    return {key: data[key] for key in data.files}

