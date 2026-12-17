import numpy as np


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


