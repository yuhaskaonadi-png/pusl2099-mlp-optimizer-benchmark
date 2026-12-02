import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from src.mlp import MLP
from src.optimizers.sgd import SGD, SGDMomentum
from src.train import train

rng = np.random.default_rng(0)
X = rng.normal(size=(120, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 1).astype(int)
data = (X[:90], y[:90], X[90:], y[90:])

for name, cls, kw in [("SGD", SGD, {"lr": 0.05}),
                      ("SGDMomentum", SGDMomentum, {"lr": 0.05, "momentum": 0.9})]:
    model = MLP([4, 8, 3], activation="relu", seed=42)
    opt = cls(**kw)
    h = train(model, opt, data, epochs=30, batch_size=16, seed=42)
    first, last = h["train_loss"][0], h["train_loss"][-1]
    print(f"{name}: loss {first:.4f} -> {last:.4f}, val_acc {h['val_accuracy'][-1]:.1f}%")
    assert last < first, f"{name}: loss did not decrease!"

print("PASS: both optimizers reduce loss on tiny data.")