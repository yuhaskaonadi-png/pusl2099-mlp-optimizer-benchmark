import numpy as np
from src.data import (generate_distance_matrix, nearest_neighbour_tour, two_opt,
                      tour_length, make_examples, get_data)


def test_matrix_symmetric_zero_diag():
    D = generate_distance_matrix(12, np.random.default_rng(0))
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)


def test_tours_visit_every_city_once():
    D = generate_distance_matrix(15, np.random.default_rng(1))
    t = nearest_neighbour_tour(D, 3)
    assert sorted(t) == list(range(15)) and t[0] == 3
    t2 = two_opt(D, t)
    assert sorted(t2) == list(range(15)) and t2[0] == 3
    assert tour_length(D, t2) <= tour_length(D, t) + 1e-9


def test_example_shapes_and_masking():
    D = generate_distance_matrix(10, np.random.default_rng(2))
    X, y = make_examples(D, 0)
    assert X.shape == (9, 20) and y.shape == (9,)
    # label must never be an already-visited city
    for xi, yi in zip(X, y):
        assert xi[10 + yi] == 0.0


def test_split_by_instance_and_reproducible():
    a = get_data(8, 20, seed=5)
    b = get_data(8, 20, seed=5)
    assert np.array_equal(a["X_train"], b["X_train"])
    assert len(a["X_train"]) + len(a["X_val"]) + len(a["X_test"]) == 20 * 7
