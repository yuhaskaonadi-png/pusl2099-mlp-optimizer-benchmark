"""
data.py - Data preparation for the MLP routing decision block.

Problem framing
---------------
A tour is built one decision at a time. At each step the MLP sees the
CURRENT STATE (where we are, what is already visited, how far each city is)
and predicts the NEXT city. One TSP instance with N cities gives N-1
labelled decisions (the return to the start is added automatically).

Feature vector (length 2N, "masked" design):
  [ closeness_1..N , visited_1..N ]
  closeness_j = 1 - d(current, j) / d_max   if city j is unvisited
              = 0                           if city j is visited
  visited_j   = 1 if city j already visited, else 0

Why this design: visited cities are removed from the distance information,
so the network does not have to learn the "ignore visited cities" rule from
scratch. Larger closeness = nearer, so the label is the arg-max of the
closeness block among unvisited cities. This is the same information as the
raw distances, just arranged so the MLP can learn it with a small dataset.

Label: next city on a reference tour (nearest-neighbour by default, or a
2-opt improved tour with label_method="two_opt").

Splits are made BY INSTANCE (70/15/15) so no city instance is shared between
train, validation and test.
"""
import numpy as np
import pandas as pd

D_MIN, D_MAX = 0.63, 126.8          # range observed in the supplied CSV


# ----------------------------------------------------------------------------
# Loading / generating distance matrices
# ----------------------------------------------------------------------------
def load_distance_matrix(csv_path):
    """Load and validate the supplied square, symmetric distance CSV."""
    frame = pd.read_csv(csv_path, index_col=0)
    if frame.shape[0] != frame.shape[1]:
        raise ValueError("The distance matrix must be square.")
    D = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(D).all():
        raise ValueError("The distance matrix contains NaN or infinite values.")
    if (D < 0).any():
        raise ValueError("Distances cannot be negative.")
    if not np.allclose(D, D.T, atol=1e-4):
        raise ValueError("Expected a symmetric matrix.")
    if not np.allclose(np.diag(D), 0.0, atol=1e-4):
        raise ValueError("The diagonal must be zero.")
    if D.shape[0] < 3:
        raise ValueError("At least three cities are required.")
    return D


def generate_distance_matrix(n_cities, rng, mode="weighted"):
    """Synthetic symmetric distance matrix.

    weighted  : random edge weights in [D_MIN, D_MAX] (same structure as the CSV)
    euclidean : random 2-D points, Euclidean distances (satisfies triangle ineq.)
    """
    if n_cities < 3:
        raise ValueError("n_cities must be at least 3.")
    if mode == "weighted":
        upper = np.triu(rng.uniform(D_MIN, D_MAX, (n_cities, n_cities)), k=1)
        D = upper + upper.T
    elif mode == "euclidean":
        pts = rng.uniform(0.0, 90.0, (n_cities, 2))
        D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    else:
        raise ValueError("mode must be 'weighted' or 'euclidean'.")
    np.fill_diagonal(D, 0.0)
    return D


def subsample_matrix(D, n_cities, rng):
    """Pick n_cities random cities from a larger matrix (e.g. the real 100x100)."""
    idx = rng.choice(D.shape[0], size=n_cities, replace=False)
    return D[np.ix_(idx, idx)]


# ----------------------------------------------------------------------------
# Reference tours (these provide the labels)
# ----------------------------------------------------------------------------
def tour_length(D, tour):
    """Length of a closed tour given as [c0, c1, ..., c_{N-1}] (no repeat)."""
    t = np.asarray(tour)
    return float(D[t, np.roll(t, -1)].sum())


def nearest_neighbour_tour(D, start=0):
    """Greedy tour: always go to the nearest unvisited city. Returns N cities."""
    n = D.shape[0]
    visited = np.zeros(n, bool)
    visited[start] = True
    tour, cur = [int(start)], int(start)
    for _ in range(n - 1):
        cand = np.flatnonzero(~visited)
        cur = int(cand[np.argmin(D[cur, cand])])
        visited[cur] = True
        tour.append(cur)
    return tour


def two_opt(D, tour, max_passes=50):
    """Improve a tour with 2-opt (start city stays at position 0)."""
    t = list(tour)
    n = len(t)
    for _ in range(max_passes):
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = t[i - 1], t[i]
                c, d = t[j], t[(j + 1) % n]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-12:
                    t[i:j + 1] = reversed(t[i:j + 1])
                    improved = True
        if not improved:
            break
    return t


def reference_tour(D, start, method="nn"):
    t = nearest_neighbour_tour(D, start)
    return two_opt(D, t) if method == "two_opt" else t


# ----------------------------------------------------------------------------
# Tour -> classification examples
# ----------------------------------------------------------------------------
def state_features(D_scaled, current, visited):
    """Build the 2N feature vector described in the module docstring."""
    closeness = np.where(visited > 0, 0.0, 1.0 - D_scaled[current])
    return np.concatenate([closeness, visited]).astype(np.float32)


def make_examples(D, start, method="nn"):
    """All N-1 (state, next_city) pairs of one reference tour."""
    n = D.shape[0]
    Ds = D / D.max()
    tour = reference_tour(D, start, method)
    visited = np.zeros(n, np.float32)
    X, y = [], []
    for step in range(n - 1):
        visited[tour[step]] = 1.0
        X.append(state_features(Ds, tour[step], visited))
        y.append(tour[step + 1])
    return np.asarray(X), np.asarray(y, dtype=np.int64)


def _instance(D, rng, n_starts, method):
    starts = rng.choice(D.shape[0], size=min(n_starts, D.shape[0]), replace=False)
    parts = [make_examples(D, int(s), method) for s in starts]
    return (np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]))


def _combine(groups, idx, rng):
    X = np.concatenate([groups[i][0] for i in idx])
    y = np.concatenate([groups[i][1] for i in idx])
    order = rng.permutation(len(y))
    return X[order], y[order]


# ----------------------------------------------------------------------------
# Public API (same names/signatures the other modules already use)
# ----------------------------------------------------------------------------
def get_data(n_cities=20, n_instances=300, seed=42, real_csv_path=None,
             synthetic_mode="weighted", n_starts_per_instance=1,
             label_method="nn"):
    """Return a dict with train/val/test arrays (70/15/15 split BY INSTANCE).

    If real_csv_path is given, the real matrix is kept as a separate
    evaluation set (X_real, y_real): n_cities random cities are sampled from
    it several times, so a model trained with n_cities can be tested on it.
    """
    if n_instances < 7:
        raise ValueError("Use at least 7 instances for a 70/15/15 split.")
    rng = np.random.default_rng(seed)

    groups = []
    for _ in range(n_instances):
        D = generate_distance_matrix(n_cities, rng, synthetic_mode)
        groups.append(_instance(D, rng, n_starts_per_instance, label_method))

    order = rng.permutation(n_instances)
    n_tr, n_va = int(0.70 * n_instances), int(0.15 * n_instances)
    srng = np.random.default_rng(seed + 1)
    X_tr, y_tr = _combine(groups, order[:n_tr], srng)
    X_va, y_va = _combine(groups, order[n_tr:n_tr + n_va], srng)
    X_te, y_te = _combine(groups, order[n_tr + n_va:], srng)

    data = {"X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va,
            "X_test": X_te, "y_test": y_te, "input_dim": 2 * n_cities,
            "num_classes": n_cities, "n_cities": n_cities, "seed": seed}

    if real_csv_path is not None:
        Dreal = load_distance_matrix(real_csv_path)
        rrng = np.random.default_rng(seed + 100)
        parts = []
        for _ in range(20):
            sub = Dreal if Dreal.shape[0] == n_cities else \
                subsample_matrix(Dreal, n_cities, rrng)
            parts.append(_instance(sub, rrng, 1, label_method))
        data["X_real"] = np.concatenate([p[0] for p in parts])
        data["y_real"] = np.concatenate([p[1] for p in parts])
        data["real_distance_matrix"] = Dreal
    return data


def get_data_tuple(n_cities=20, n_instances=300, seed=42, **kwargs):
    """(X_train, y_train, X_val, y_val, X_test, y_test) for train.py."""
    d = get_data(n_cities=n_cities, n_instances=n_instances, seed=seed, **kwargs)
    return (d["X_train"], d["y_train"], d["X_val"], d["y_val"],
            d["X_test"], d["y_test"])


if __name__ == "__main__":
    import os
    csv = next((p for p in ("data/tsp_data_100_distance_matrix.csv",
                            "tsp_data_100_distance_matrix.csv")
                if os.path.exists(p)), None)
    d = get_data(n_cities=20, n_instances=300, seed=42, real_csv_path=csv)
    for s in ("train", "val", "test"):
        print(f"{s:>5}: X={d['X_' + s].shape}, y={d['y_' + s].shape}")
    print("Input dim:", d["input_dim"], "| classes:", d["num_classes"])
    print("Real CSV:", "found" if csv else "NOT found (put it in data/)")
    rng = np.random.default_rng(0)
    D = generate_distance_matrix(10, rng)
    nn = nearest_neighbour_tour(D, 0)
    print("n=10 NN tour:", nn, "length %.2f" % tour_length(D, nn))
    print("n=10 2-opt  :", two_opt(D, nn), "length %.2f" % tour_length(D, two_opt(D, nn)))
