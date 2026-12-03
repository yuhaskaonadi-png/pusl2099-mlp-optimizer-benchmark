"""
tour_eval.py - Turn the trained MLP into a complete tour and measure its quality.

The MLP predicts ONE next city. To answer the primary task ("visit all cities
and return to the start") we call it repeatedly:
  1. build the state features (current city, visited mask),
  2. forward pass -> probabilities over cities,
  3. set visited cities to probability 0 (hard constraint: visit each city once),
  4. move to the arg-max city,
  5. after N-1 moves, return to the start city.
The result is ALWAYS a valid Hamiltonian cycle, because of the masking in 3.
"""
import numpy as np
from src.data import (state_features, nearest_neighbour_tour, two_opt,
                      tour_length)


def mlp_tour(model, D, start=0):
    """Greedy tour built from the MLP's predictions (masked arg-max)."""
    n = D.shape[0]
    Ds = D / D.max()
    visited = np.zeros(n, np.float32)
    tour, cur = [int(start)], int(start)
    visited[cur] = 1.0
    for _ in range(n - 1):
        x = state_features(Ds, cur, visited)[None, :]
        p = model.forward(x)[0].copy()
        p[visited > 0] = -1.0                 # forbid visited cities
        cur = int(np.argmax(p))
        visited[cur] = 1.0
        tour.append(cur)
    return tour


def is_valid_tour(tour, n):
    return len(tour) == n and sorted(tour) == list(range(n))


def evaluate_tours(model, matrices, rng):
    """Mean tour length: MLP vs nearest-neighbour vs 2-opt vs random."""
    rows = {"MLP": [], "NearestNeighbour": [], "NN+2opt": [], "Random": []}
    for D in matrices:
        n = D.shape[0]
        s = int(rng.integers(n))
        t_mlp = mlp_tour(model, D, s)
        assert is_valid_tour(t_mlp, n)
        t_nn = nearest_neighbour_tour(D, s)
        rows["MLP"].append(tour_length(D, t_mlp))
        rows["NearestNeighbour"].append(tour_length(D, t_nn))
        rows["NN+2opt"].append(tour_length(D, two_opt(D, t_nn)))
        rows["Random"].append(tour_length(D, rng.permutation(n)))
    return {k: float(np.mean(v)) for k, v in rows.items()}
