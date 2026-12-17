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


def cross_entropy(probs, y):
    correct_props = probs(np.arange(len(y)), y)
    losses = -np.log(correct_props + 1e-12)
    return np.mean(losses)


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)

def ReLu(z):
    return np.maximum(0,z)

def forward(params, X):
    A_prev = X
    num_layers = len(params) // 2

    for l in range(1, num_layers):
        Z = A_prev @ params[f"W{l}"] + params[f"b{l}"]
        A_prev = ReLu(Z)

    return A_prev @ params[f"W{num_layers}"] + params[f"b{num_layers}"]


params = init_params([784, 128, 64, 10])
X_dummy = np.random.default_rng().standard_normal((1, 784))

print(forward(params, X_dummy).shape)

# def backward(params, cache, probs, y):
