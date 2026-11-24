import time
import numpy as np


def _accuracy(model, X, y):
    probs = model.forward(X)
    return float(np.mean(np.argmax(probs, axis=1) == y)) * 100


def train(model, optimizer, data, epochs, batch_size, seed):
    """Return per-epoch lists: train_loss, val_loss, val_accuracy, epoch_time"""
    X_train, y_train, X_val, y_val = data[0], data[1], data[2], data[3]
    rng = np.random.default_rng(seed)
    n = len(X_train)

    train_loss, val_loss, val_acc, epoch_time = [], [], [], []

    for _ in range(epochs):
        t0 = time.perf_counter()
        order = rng.permutation(n)
        losses = []
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            Xb, yb = X_train[idx], y_train[idx]
            y_hat = model.forward(Xb)
            losses.append(model.loss(y_hat, yb))
            grads = model.backward(yb)
            optimizer.update(model.params, grads)
        epoch_time.append(time.perf_counter() - t0)

        train_loss.append(float(np.mean(losses)))
        val_loss.append(float(model.loss(model.forward(X_val), y_val)))
        val_acc.append(_accuracy(model, X_val, y_val))

    return {"train_loss": train_loss, "val_loss": val_loss,
            "val_accuracy": val_acc, "epoch_time": epoch_time}