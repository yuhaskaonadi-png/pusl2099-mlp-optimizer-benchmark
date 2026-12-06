"""complexity_check.py - measure forward+backward time against batch size B and parameter count P.

Run from the repo root:  python -m src.complexity_check
Theory (Section A4): one forward+backward pass costs O(B*P), so the time should grow
roughly linearly with B (at fixed P) and with P (at fixed B).
"""

import time
import numpy as np
from src.mlp import MLP


def time_fb(model, X, y, repeats=200):
    model.forward(X)
    model.backward(y)  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        model.forward(X)
        model.backward(y)
    return (time.perf_counter() - t0) / repeats * 1000  # ms per forward+backward


def n_params(dims):
    return sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))


def main():
    rng = np.random.default_rng(0)
    # (a) vary batch size, fixed architecture [40, 64, 32, 20]
    dims = [40, 64, 32, 20]
    print(f"(a) batch size vs time, P = {n_params(dims)}")
    print(f"{'B':>6} {'ms/step':>10} {'ms per sample':>14}")
    for B in (8, 16, 32, 64, 128, 256, 512, 1024):
        X = rng.normal(size=(B, 40))
        y = rng.integers(0, 20, B)
        m = MLP(dims, seed=0)
        t = time_fb(m, X, y)
        print(f"{B:>6} {t:>10.4f} {t / B:>14.5f}")
    # (b) vary hidden width, fixed batch size 256 (large enough that matrix products dominate)
    print("\n(b) parameter count vs time, B = 256")
    print(f"{'hidden':>8} {'P':>9} {'ms/step':>10}")
    for h in (16, 32, 64, 128, 256, 512, 1024):
        dims = [40, h, h, 20]
        X = rng.normal(size=(256, 40))
        y = rng.integers(0, 20, 256)
        m = MLP(dims, seed=0)
        print(f"{h:>8} {n_params(dims):>9} {time_fb(m, X, y, 50):>10.4f}")


if __name__ == "__main__":
    main()
