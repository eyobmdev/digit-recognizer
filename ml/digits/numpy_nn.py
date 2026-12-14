import numpy as np


def init_params(layer_sizes, seed):
    rng = np.random.default_rng(seed)
    params = {}

    for i in range(len(layer_sizes) - 1):
        params[f"w{i+1}"] = (
            rng.standard_normal((layer_sizes[i], layer_sizes[i + 1]))
            * np.sqrt(2 / layer_sizes[i])
        )

        params[f"b{i+1}"] = np.zeros(layer_sizes[i + 1])

    return params
params = init_params([784, 128, 64, 10], 42)


def softmax(logits):
    ze = np.exp(logits - np.max(logits))
    z = ze / np.sum(ze) 
    return z
print(softmax([1000, 999, 998]))