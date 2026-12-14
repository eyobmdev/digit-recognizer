import numpy as np


def init_params(layer_sizes, seed=42):
    rng = np.random.default_rng(seed)
    params = {}

    for i in range(len(layer_sizes) - 1):
        params[f"W{i+1}"] = (
            rng.standard_normal((layer_sizes[i], layer_sizes[i + 1]))
            * np.sqrt(2 / layer_sizes[i])
        )
        params[f"b{i+1}"] = np.zeros(layer_sizes[i + 1])

    return params
# init_params([784, 128, 64, 10])


def cross_entropy(probs, y):
    correct_props = probs(np.arange(len(y)), y)
    losses = -np.log(correct_props + 1e-12)
    return np.mean(losses)


def softmax(logits):
    ze = np.exp(logits - np.max(logits))
    z = ze / np.sum(ze) 
    return z
# print(softmax([1000, 999, 998]))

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
