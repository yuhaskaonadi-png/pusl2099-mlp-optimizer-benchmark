"""
demo.py - Evidence run for the report screenshots (Appendix B.2).

  python -m src.demo --n 10  --instances 300 --epochs 40     # small n: show the tour
  python -m src.demo --n 100 --instances 100 --epochs 20     # larger n: show elapsed time
  python -m src.demo --n 20  --csv data/tsp_data_100_distance_matrix.csv   # real data

Prints the predicted tour, its length vs baselines, and elapsed times.
"""
import argparse
import time
import numpy as np
from src.data import get_data, generate_distance_matrix, subsample_matrix, \
    load_distance_matrix
from src.mlp import MLP
from src.optimizers import Adam
from src.train import train
from src.tour_eval import mlp_tour, evaluate_tours, is_valid_tour
from src.data import tour_length


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--instances", type=int, default=300)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--csv", default=None, help="real distance matrix CSV")
    a = p.parse_args()

    t0 = time.perf_counter()
    d = get_data(n_cities=a.n, n_instances=a.instances, seed=a.seed)
    t_data = time.perf_counter() - t0
    data = (d["X_train"], d["y_train"], d["X_val"], d["y_val"])
    print(f"[data ] n={a.n} instances={a.instances} train rows={len(data[0])} "
          f"input_dim={d['input_dim']}  ({t_data:.2f}s)")

    model = MLP([d["input_dim"], 64, 32, a.n], seed=a.seed)
    t0 = time.perf_counter()
    h = train(model, Adam(0.001), data, a.epochs, 32, a.seed)
    t_train = time.perf_counter() - t0
    test_acc = model.accuracy(d["X_test"], d["y_test"])
    print(f"[train] Adam, {a.epochs} epochs  ({t_train:.2f}s total, "
          f"{1000 * t_train / a.epochs:.1f} ms/epoch)")
    print(f"[test ] next-city accuracy = {test_acc:.1f}%  (chance = {100 / a.n:.1f}%)")

    rng = np.random.default_rng(a.seed + 7)
    D = generate_distance_matrix(a.n, rng)
    t0 = time.perf_counter()
    tour = mlp_tour(model, D, start=0)
    t_inf = time.perf_counter() - t0
    print(f"\n[tour ] start=0 -> {tour} -> 0")
    print(f"[tour ] valid Hamiltonian cycle: {is_valid_tour(tour, a.n)}, "
          f"length = {tour_length(D, tour):.2f}, built in {t_inf * 1000:.1f} ms")

    mats = [generate_distance_matrix(a.n, rng) for _ in range(30)]
    print("\n[synthetic, mean tour length over 30 unseen instances]")
    for k, v in evaluate_tours(model, mats, rng).items():
        print(f"   {k:<17} {v:8.2f}")

    if a.csv:
        Dr = load_distance_matrix(a.csv)
        mats = [Dr if Dr.shape[0] == a.n else subsample_matrix(Dr, a.n, rng)
                for _ in range(30)]
        print(f"\n[REAL CSV ({Dr.shape[0]} cities), mean tour length]")
        for k, v in evaluate_tours(model, mats, rng).items():
            print(f"   {k:<17} {v:8.2f}")


if __name__ == "__main__":
    main()
