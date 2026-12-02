import os
import numpy as np
import pandas as pd

SYNTHETIC_MIN_DISTANCE = 0.63
SYNTHETIC_MAX_DISTANCE = 126.8

def load_distance_matrix(csv_path):
    """Load and validate a square, symmetric city-distance CSV."""
    frame = pd.read_csv(csv_path, index_col=0)

    if frame.shape[0] != frame.shape[1]:
        raise ValueError("The distance matrix must be square.")

    if list(frame.index) != list(frame.columns):
        raise ValueError(
            "Row and column city labels must match and be in the same order."
        )

    try:
        distances = frame.to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("All distance-matrix cells must be numeric.") from exc

    if not np.isfinite(distances).all():
        raise ValueError("The distance matrix contains NaN or infinite values.")
    if np.any(distances < 0):
        raise ValueError("Distances cannot be negative.")
    if not np.allclose(distances, distances.T, atol=1e-4):
        raise ValueError("This implementation expects a symmetric matrix.")
    if not np.allclose(np.diag(distances), 0.0, atol=1e-4):
        raise ValueError("The diagonal should contain zero distances.")
    if distances.shape[0] < 3:
        raise ValueError("At least three cities are required.")

    return distances

def generate_synthetic_distance_matrix(n_cities, rng, mode="weighted"):
    """Generate a synthetic distance matrix with the same square format.

    mode='weighted' creates random symmetric edge weights. This matches the
    structural properties of the supplied CSV more closely.

    mode='euclidean' creates random 2D city coordinates and computes their
    Euclidean distances. Use this if the module leader specifically expects
    cities generated from coordinates.
    """
    if n_cities < 3:
        raise ValueError("n_cities must be at least 3.")

    if mode == "weighted":
        upper = rng.uniform(
            SYNTHETIC_MIN_DISTANCE,
            SYNTHETIC_MAX_DISTANCE,
            size=(n_cities, n_cities),
        )
        distances = np.triu(upper, k=1)
        distances = distances + distances.T

    elif mode == "euclidean":
        coordinates = rng.uniform(0.0, 90.0, size=(n_cities, 2))
        differences = coordinates[:, None, :] - coordinates[None, :, :]
        distances = np.sqrt(np.sum(differences ** 2, axis=2))

    else:
        raise ValueError("mode must be either 'weighted' or 'euclidean'.")

    np.fill_diagonal(distances, 0.0)
    return distances.astype(np.float32)

def nearest_neighbour_tour(distances, start=0):
    """Build a reference tour by repeatedly visiting the nearest unvisited city.

    The starting city is appended again at the end to close the tour.
    """
    n_cities = distances.shape[0]
    if not 0 <= start < n_cities:
        raise ValueError("start must be a valid city index.")

    visited = np.zeros(n_cities, dtype=bool)
    visited[start] = True
    route = [int(start)]
    current = int(start)

    for _ in range(n_cities - 1):
        candidates = np.flatnonzero(~visited)
        next_city = int(candidates[np.argmin(distances[current, candidates])])
        route.append(next_city)
        visited[next_city] = True
        current = next_city

    route.append(int(start))
    return route

def make_examples(distances, rng, n_starts=1):
    """Convert one distance matrix into MLP input rows and next-city labels.

    Each feature row contains four blocks, each of length N:
      1. Current-city one-hot vector.
      2. Visited-city mask (1 means already visited).
      3. Normalised distances from the current city to all cities.
      4. Starting-city one-hot vector.

    The target is the index of the next city in the nearest-neighbour tour.
    The final return to the start is not a classification target; it is added
    deterministically after all N cities have been visited.
    """
    n_cities = distances.shape[0]
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1.")

    scale = float(distances.max())
    if scale <= 0:
        raise ValueError("At least one positive distance is required.")
    scaled_distances = distances / scale

    starts = rng.choice(n_cities, size=min(n_starts, n_cities), replace=False)
    feature_rows = []
    target_labels = []

    for start in starts:
        route = nearest_neighbour_tour(distances, start=int(start))
        visited = np.zeros(n_cities, dtype=np.float32)

        start_one_hot = np.zeros(n_cities, dtype=np.float32)
        start_one_hot[int(start)] = 1.0

        # There are N-1 next-city decisions. Returning to start is automatic.
        for step in range(n_cities - 1):
            current_city = int(route[step])
            next_city = int(route[step + 1])
            visited[current_city] = 1.0

            current_one_hot = np.zeros(n_cities, dtype=np.float32)
            current_one_hot[current_city] = 1.0

            distance_row = scaled_distances[current_city].astype(np.float32)

            features = np.concatenate(
                [current_one_hot, visited, distance_row, start_one_hot]
            )
            feature_rows.append(features)
            target_labels.append(next_city)

    X = np.asarray(feature_rows, dtype=np.float32)
    y = np.asarray(target_labels, dtype=np.int64)
    return X, y


def _combine_groups(groups, indices, rng):
    """Combine complete city instances, then shuffle their state rows."""
    X = np.concatenate([groups[i][0] for i in indices], axis=0)
    y = np.concatenate([groups[i][1] for i in indices], axis=0)

    row_order = rng.permutation(len(y))
    return X[row_order], y[row_order]


def get_data(
    n_cities=100,
    n_instances=50,
    seed=42,
    real_csv_path=None,
    synthetic_mode="weighted",
    n_starts_per_instance=1,
):
    """Return reproducible train/validation/test arrays and optional real data.

    The synthetic instances are split 70%/15%/15% BEFORE their rows are
    combined. This prevents states from the same city instance appearing in
    both training and test sets.

    Returns a dictionary containing X_train, y_train, X_val, y_val, X_test,
    y_test, input_dim, num_classes, n_cities, and seed. If real_csv_path is
    supplied, it also returns X_real, y_real, and real_distance_matrix.
    """
    if n_cities < 3:
        raise ValueError("n_cities must be at least 3.")
    if n_instances < 7:
        raise ValueError("Use at least 7 synthetic instances for a 70/15/15 split.")
    if n_starts_per_instance < 1:
        raise ValueError("n_starts_per_instance must be at least 1.")

    rng = np.random.default_rng(seed)
    groups = []

    # Each group contains the examples from one independent TSP instance.
    for _ in range(n_instances):
        matrix = generate_synthetic_distance_matrix(
            n_cities=n_cities,
            rng=rng,
            mode=synthetic_mode,
        )
        X_instance, y_instance = make_examples(
            matrix,
            rng,
            n_starts=n_starts_per_instance,
        )
        groups.append((X_instance, y_instance))

    # Split by complete instances, not by individual decision rows.
    instance_order = rng.permutation(n_instances)
    n_train = int(0.70 * n_instances)
    n_val = int(0.15 * n_instances)

    train_indices = instance_order[:n_train]
    val_indices = instance_order[n_train:n_train + n_val]
    test_indices = instance_order[n_train + n_val:]

    shuffle_rng = np.random.default_rng(seed + 1)
    X_train, y_train = _combine_groups(groups, train_indices, shuffle_rng)
    X_val, y_val = _combine_groups(groups, val_indices, shuffle_rng)
    X_test, y_test = _combine_groups(groups, test_indices, shuffle_rng)

    data = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "input_dim": 4 * n_cities,
        "num_classes": n_cities,
        "n_cities": n_cities,
        "seed": seed,
    }

    # Keep the supplied real matrix separate for an additional evaluation.
    if real_csv_path is not None:
        real_matrix = load_distance_matrix(real_csv_path)
        if real_matrix.shape[0] != n_cities:
            raise ValueError(
                f"Real dataset has {real_matrix.shape[0]} cities, "
                f"but n_cities={n_cities}."
            )

        real_rng = np.random.default_rng(seed + 100)
        X_real, y_real = make_examples(
            real_matrix,
            real_rng,
            n_starts=min(5, n_cities),
        )
        data["X_real"] = X_real
        data["y_real"] = y_real
        data["real_distance_matrix"] = real_matrix

    return data



def get_data_tuple(n_cities=100, n_instances=50, seed=42, **kwargs):
    """Return (X_train, y_train, X_val, y_val, X_test, y_test) as a plain tuple.

    This is the format used by train.py (data[0..3]) and experiments.py.
    kwargs are passed to get_data (e.g. synthetic_mode, n_starts_per_instance).
    """
    d = get_data(n_cities=n_cities, n_instances=n_instances, seed=seed, **kwargs)
    return (d["X_train"], d["y_train"], d["X_val"], d["y_val"],
            d["X_test"], d["y_test"])


if __name__ == "__main__":
    csv_candidate = None
    for path in (
        "data/tsp_data_100_distance_matrix.csv",
        "tsp_data_100_distance_matrix.csv",
    ):
        if os.path.exists(path):
            csv_candidate = path
            break

    dataset = get_data(
        n_cities=100,
        n_instances=50,
        seed=42,
        real_csv_path=csv_candidate,
    )

    for split_name in ("train", "val", "test"):
        X = dataset[f"X_{split_name}"]
        y = dataset[f"y_{split_name}"]
        print(f"{split_name:>5}: X={X.shape}, y={y.shape}")

    print("Input dimension:", dataset["input_dim"])
    print("Number of output classes:", dataset["num_classes"])
    if "X_real" in dataset:
        print("Real-data examples:", dataset["X_real"].shape)import os
import numpy as np
import pandas as pd

SYNTHETIC_MIN_DISTANCE = 0.63
SYNTHETIC_MAX_DISTANCE = 126.8

def load_distance_matrix(csv_path):
    """Load and validate a square, symmetric city-distance CSV."""
    frame = pd.read_csv(csv_path, index_col=0)

    if frame.shape[0] != frame.shape[1]:
        raise ValueError("The distance matrix must be square.")

    if list(frame.index) != list(frame.columns):
        raise ValueError(
            "Row and column city labels must match and be in the same order."
        )

    try:
        distances = frame.to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("All distance-matrix cells must be numeric.") from exc

    if not np.isfinite(distances).all():
        raise ValueError("The distance matrix contains NaN or infinite values.")
    if np.any(distances < 0):
        raise ValueError("Distances cannot be negative.")
    if not np.allclose(distances, distances.T, atol=1e-4):
        raise ValueError("This implementation expects a symmetric matrix.")
    if not np.allclose(np.diag(distances), 0.0, atol=1e-4):
        raise ValueError("The diagonal should contain zero distances.")
    if distances.shape[0] < 3:
        raise ValueError("At least three cities are required.")

    return distances

def generate_synthetic_distance_matrix(n_cities, rng, mode="weighted"):
    """Generate a synthetic distance matrix with the same square format.

    mode='weighted' creates random symmetric edge weights. This matches the
    structural properties of the supplied CSV more closely.

    mode='euclidean' creates random 2D city coordinates and computes their
    Euclidean distances. Use this if the module leader specifically expects
    cities generated from coordinates.
    """
    if n_cities < 3:
        raise ValueError("n_cities must be at least 3.")

    if mode == "weighted":
        upper = rng.uniform(
            SYNTHETIC_MIN_DISTANCE,
            SYNTHETIC_MAX_DISTANCE,
            size=(n_cities, n_cities),
        )
        distances = np.triu(upper, k=1)
        distances = distances + distances.T

    elif mode == "euclidean":
        coordinates = rng.uniform(0.0, 90.0, size=(n_cities, 2))
        differences = coordinates[:, None, :] - coordinates[None, :, :]
        distances = np.sqrt(np.sum(differences ** 2, axis=2))

    else:
        raise ValueError("mode must be either 'weighted' or 'euclidean'.")

    np.fill_diagonal(distances, 0.0)
    return distances.astype(np.float32)

def nearest_neighbour_tour(distances, start=0):
    """Build a reference tour by repeatedly visiting the nearest unvisited city.

    The starting city is appended again at the end to close the tour.
    """
    n_cities = distances.shape[0]
    if not 0 <= start < n_cities:
        raise ValueError("start must be a valid city index.")

    visited = np.zeros(n_cities, dtype=bool)
    visited[start] = True
    route = [int(start)]
    current = int(start)

    for _ in range(n_cities - 1):
        candidates = np.flatnonzero(~visited)
        next_city = int(candidates[np.argmin(distances[current, candidates])])
        route.append(next_city)
        visited[next_city] = True
        current = next_city

    route.append(int(start))
    return route

def make_examples(distances, rng, n_starts=1):
    """Convert one distance matrix into MLP input rows and next-city labels.

    Each feature row contains four blocks, each of length N:
      1. Current-city one-hot vector.
      2. Visited-city mask (1 means already visited).
      3. Normalised distances from the current city to all cities.
      4. Starting-city one-hot vector.

    The target is the index of the next city in the nearest-neighbour tour.
    The final return to the start is not a classification target; it is added
    deterministically after all N cities have been visited.
    """
    n_cities = distances.shape[0]
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1.")

    scale = float(distances.max())
    if scale <= 0:
        raise ValueError("At least one positive distance is required.")
    scaled_distances = distances / scale

    starts = rng.choice(n_cities, size=min(n_starts, n_cities), replace=False)
    feature_rows = []
    target_labels = []

    for start in starts:
        route = nearest_neighbour_tour(distances, start=int(start))
        visited = np.zeros(n_cities, dtype=np.float32)

        start_one_hot = np.zeros(n_cities, dtype=np.float32)
        start_one_hot[int(start)] = 1.0

        # There are N-1 next-city decisions. Returning to start is automatic.
        for step in range(n_cities - 1):
            current_city = int(route[step])
            next_city = int(route[step + 1])
            visited[current_city] = 1.0

            current_one_hot = np.zeros(n_cities, dtype=np.float32)
            current_one_hot[current_city] = 1.0

            distance_row = scaled_distances[current_city].astype(np.float32)

            features = np.concatenate(
                [current_one_hot, visited, distance_row, start_one_hot]
            )
            feature_rows.append(features)
            target_labels.append(next_city)

    X = np.asarray(feature_rows, dtype=np.float32)
    y = np.asarray(target_labels, dtype=np.int64)
    return X, y


def _combine_groups(groups, indices, rng):
    """Combine complete city instances, then shuffle their state rows."""
    X = np.concatenate([groups[i][0] for i in indices], axis=0)
    y = np.concatenate([groups[i][1] for i in indices], axis=0)

    row_order = rng.permutation(len(y))
    return X[row_order], y[row_order]


def get_data(
    n_cities=100,
    n_instances=50,
    seed=42,
    real_csv_path=None,
    synthetic_mode="weighted",
    n_starts_per_instance=1,
):
    """Return reproducible train/validation/test arrays and optional real data.

    The synthetic instances are split 70%/15%/15% BEFORE their rows are
    combined. This prevents states from the same city instance appearing in
    both training and test sets.

    Returns a dictionary containing X_train, y_train, X_val, y_val, X_test,
    y_test, input_dim, num_classes, n_cities, and seed. If real_csv_path is
    supplied, it also returns X_real, y_real, and real_distance_matrix.
    """
    if n_cities < 3:
        raise ValueError("n_cities must be at least 3.")
    if n_instances < 7:
        raise ValueError("Use at least 7 synthetic instances for a 70/15/15 split.")
    if n_starts_per_instance < 1:
        raise ValueError("n_starts_per_instance must be at least 1.")

    rng = np.random.default_rng(seed)
    groups = []

    # Each group contains the examples from one independent TSP instance.
    for _ in range(n_instances):
        matrix = generate_synthetic_distance_matrix(
            n_cities=n_cities,
            rng=rng,
            mode=synthetic_mode,
        )
        X_instance, y_instance = make_examples(
            matrix,
            rng,
            n_starts=n_starts_per_instance,
        )
        groups.append((X_instance, y_instance))

    # Split by complete instances, not by individual decision rows.
    instance_order = rng.permutation(n_instances)
    n_train = int(0.70 * n_instances)
    n_val = int(0.15 * n_instances)

    train_indices = instance_order[:n_train]
    val_indices = instance_order[n_train:n_train + n_val]
    test_indices = instance_order[n_train + n_val:]

    shuffle_rng = np.random.default_rng(seed + 1)
    X_train, y_train = _combine_groups(groups, train_indices, shuffle_rng)
    X_val, y_val = _combine_groups(groups, val_indices, shuffle_rng)
    X_test, y_test = _combine_groups(groups, test_indices, shuffle_rng)

    data = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "input_dim": 4 * n_cities,
        "num_classes": n_cities,
        "n_cities": n_cities,
        "seed": seed,
    }

    # Keep the supplied real matrix separate for an additional evaluation.
    if real_csv_path is not None:
        real_matrix = load_distance_matrix(real_csv_path)
        if real_matrix.shape[0] != n_cities:
            raise ValueError(
                f"Real dataset has {real_matrix.shape[0]} cities, "
                f"but n_cities={n_cities}."
            )

        real_rng = np.random.default_rng(seed + 100)
        X_real, y_real = make_examples(
            real_matrix,
            real_rng,
            n_starts=min(5, n_cities),
        )
        data["X_real"] = X_real
        data["y_real"] = y_real
        data["real_distance_matrix"] = real_matrix

    return data



def get_data_tuple(n_cities=100, n_instances=50, seed=42, **kwargs):
    """Return (X_train, y_train, X_val, y_val, X_test, y_test) as a plain tuple.

    This is the format used by train.py (data[0..3]) and experiments.py.
    kwargs are passed to get_data (e.g. synthetic_mode, n_starts_per_instance).
    """
    d = get_data(n_cities=n_cities, n_instances=n_instances, seed=seed, **kwargs)
    return (d["X_train"], d["y_train"], d["X_val"], d["y_val"],
            d["X_test"], d["y_test"])


if __name__ == "__main__":
    csv_candidate = None
    for path in (
        "data/tsp_data_100_distance_matrix.csv",
        "tsp_data_100_distance_matrix.csv",
    ):
        if os.path.exists(path):
            csv_candidate = path
            break

    dataset = get_data(
        n_cities=100,
        n_instances=50,
        seed=42,
        real_csv_path=csv_candidate,
    )

    for split_name in ("train", "val", "test"):
        X = dataset[f"X_{split_name}"]
        y = dataset[f"y_{split_name}"]
        print(f"{split_name:>5}: X={X.shape}, y={y.shape}")

    print("Input dimension:", dataset["input_dim"])
    print("Number of output classes:", dataset["num_classes"])
    if "X_real" in dataset:
        print("Real-data examples:", dataset["X_real"].shape)
