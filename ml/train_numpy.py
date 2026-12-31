import numpy as np
from digits.data import load_mnist, split_val, to_float, flatten
from digits.numpy_nn import init_params, train, predict, accuracy, save

LAYER_SIZES = [784,128,10]
EPOCHS, BATCH_SIZE, LR, SEED = 5, 64, 0.1, 42

X_train, y_train, X_test, y_test = load_mnist()
X_tr, y_tr, X_val, y_val = split_val(X_train, y_train, seed=SEED)

X_tr, X_val = flatten(to_float(X_tr)), flatten(to_float(X_val))
X_test = flatten(to_float(X_test))

params = init_params(LAYER_SIZES, seed=SEED)
history = train(params, X_tr, y_tr, X_val, y_val, EPOCHS, BATCH_SIZE, LR, SEED)

test_acc = accuracy(y_test, predict(params, X_test))
print(f"\nTEST accuracy: {test_acc:.4f}")

save(params, "artifacts/numpy_mlp.npz")
np.savez("artifacts/numpy_mlp_history.npz", **history)