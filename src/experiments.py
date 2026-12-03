"""
src/experiments.py  (Member 5: Experiments Lead)

Benchmarks 5 optimizers (SGD, SGDMomentum, AdaGrad, RMSprop, Adam) on the MLP
under a controlled, fair protocol:
  * identical architecture, epochs, batch size and data splits
  * identical initial weights per seed (model.clone_params() / set_params())
  * the SAME learning-rate grid and the SAME selection rule for every optimizer
    (lowest final VALIDATION loss; the test set is never used for tuning)
  * several seeds, reported as mean +/- SD

Run from the project root:
    python -m src.experiments --dummy --epochs 10            # quick smoke test
    python -m src.experiments --tune-lr --epochs 50 --batch-size 32   # full run
"""

import argparse
import csv
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.mlp import MLP
from src.train import train
from src.optimizers.sgd import SGD, SGDMomentum
from src.optimizers.adaptive import AdaGrad, RMSprop, Adam

OPTIMIZER_NAMES = ["SGD", "SGDMomentum", "AdaGrad", "RMSprop", "Adam"]

# Default learning rates (used only when --tune-lr is NOT given)
DEFAULT_LRS = {
    "SGD": 0.05,
    "SGDMomentum": 0.02,
    "AdaGrad": 0.01,
    "RMSprop": 0.001,
    "Adam": 0.001,
}

LR_GRID = (0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001)


# ----------------------------------------------------------------------
# Optimizer factory
# ----------------------------------------------------------------------
def make_optimizer(name, lr):
    """Build a FRESH optimizer instance (fresh state buffers) for a run."""
    if name == "SGD":
        return SGD(lr=lr)
    if name == "SGDMomentum":
        return SGDMomentum(lr=lr, momentum=0.9)
    if name == "AdaGrad":
        return AdaGrad(lr=lr)
    if name == "RMSprop":
        return RMSprop(lr=lr, rho=0.9)
    if name == "Adam":
        return Adam(lr=lr, beta1=0.9, beta2=0.999)
    raise ValueError(f"Unknown optimizer: {name}")


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def make_dummy_data(seed=42, n=1200, n_features=20, n_classes=5):
    """Small learnable dataset for smoke-testing the pipeline."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    W = rng.normal(size=(n_features, n_classes))
    y = np.argmax(X @ W, axis=1).astype(np.int64)
    n_train, n_val = int(0.7 * n), int(0.15 * n)
    return (
        X[:n_train], y[:n_train],
        X[n_train:n_train + n_val], y[n_train:n_train + n_val],
        X[n_train + n_val:], y[n_train + n_val:],
    )


def load_real_data(n_cities, n_instances, data_seed, n_starts=1,
                   mode="weighted", label_method="nn"):
    """Tuple (X_train, y_train, X_val, y_val, X_test, y_test) from Member 1."""
    from src.data import get_data_tuple
    return get_data_tuple(n_cities=n_cities, n_instances=n_instances, seed=data_seed,
                          n_starts_per_instance=n_starts,
                          synthetic_mode=mode, label_method=label_method)


# ----------------------------------------------------------------------
# One training run
# ----------------------------------------------------------------------
def run_single(name, lr, data, layer_dims, activation, init_params, model_seed,
               epochs, batch_size, shuffle_seed, evaluate_test=False):
    """
    Train one optimizer from the given initial weights.
    Returns a dict of per-epoch lists (+ test metrics if requested),
    or None if the run diverged (NaN / infinite values).
    """
    model = MLP(layer_dims, activation=activation, seed=model_seed)
    model.set_params(init_params)  # identical initial weights for every optimizer
    optimizer = make_optimizer(name, lr)

    try:
        with np.errstate(all="ignore"):
            hist = train(model, optimizer, data, epochs, batch_size, shuffle_seed)
    except (ValueError, FloatingPointError):
        return None  # AdaGrad/RMSprop/Adam raise on non-finite gradients

    if not np.all(np.isfinite(hist["val_loss"])) or not np.all(np.isfinite(hist["train_loss"])):
        return None

    if evaluate_test:
        X_test, y_test = data[4], data[5]
        with np.errstate(all="ignore"):
            hist["test_accuracy"] = float(model.accuracy(X_test, y_test))
            hist["test_loss"] = float(model.loss(model.forward(X_test), y_test))
    return hist


# ----------------------------------------------------------------------
# Fair learning-rate tuning
# ----------------------------------------------------------------------
def tune_learning_rates(data, layer_dims, activation="relu", epochs=20,
                        batch_size=32, seed=42, lr_grid=LR_GRID):
    """
    Same grid, same epochs, same initial weights, same selection rule
    (lowest final validation loss) for every optimizer.
    Returns (best_lr_dict, log_rows).
    """
    init_params = MLP(layer_dims, activation=activation, seed=seed).clone_params()
    log_rows, best = [], {}

    for name in OPTIMIZER_NAMES:
        best_loss, best_lr = np.inf, None
        for lr in lr_grid:
            hist = run_single(name, lr, data, layer_dims, activation, init_params,
                              seed, epochs, batch_size, seed)
            val_loss = np.inf if hist is None else hist["val_loss"][-1]
            val_acc = float("nan") if hist is None else hist["val_accuracy"][-1]
            log_rows.append({
                "optimizer": name, "lr": lr,
                "final_val_loss": val_loss, "final_val_accuracy": val_acc,
                "diverged": hist is None,
            })
            print(f"  [tune] {name:<12} lr={lr:<6} val_loss={val_loss:.4f}")
            if val_loss < best_loss:
                best_loss, best_lr = val_loss, lr
        if best_lr is None:  # everything diverged: fall back to smallest LR
            best_lr = min(lr_grid)
        best[name] = best_lr

    for row in log_rows:
        row["selected"] = (best[row["optimizer"]] == row["lr"])
        row["at_grid_edge"] = row["selected"] and row["lr"] in (min(lr_grid), max(lr_grid))
    return best, log_rows


# ----------------------------------------------------------------------
# Final multi-seed benchmark
# ----------------------------------------------------------------------
def run_benchmark(data, layer_dims, lrs, activation, epochs, batch_size, seeds):
    """results[name] = list of per-seed history dicts (with test metrics)."""
    results = {name: [] for name in OPTIMIZER_NAMES}
    for seed in seeds:
        init_params = MLP(layer_dims, activation=activation, seed=seed).clone_params()
        for name in OPTIMIZER_NAMES:
            hist = run_single(name, lrs[name], data, layer_dims, activation,
                              init_params, seed, epochs, batch_size, seed,
                              evaluate_test=True)
            if hist is None:
                print(f"  WARNING: {name} diverged for seed {seed}")
                continue
            results[name].append(hist)
            print(f"  seed={seed:<5} {name:<12} lr={lrs[name]:<6} "
                  f"train_loss={hist['train_loss'][-1]:.4f} "
                  f"val_acc={hist['val_accuracy'][-1]:.2f}% "
                  f"test_acc={hist['test_accuracy']:.2f}%")
    return results


def _stack(runs, key):
    return np.array([r[key] for r in runs], dtype=float)  # (n_seeds, epochs)


# ----------------------------------------------------------------------
# Plots (300 DPI)
# ----------------------------------------------------------------------
def _curve_plot(results, key, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in OPTIMIZER_NAMES:
        if not results[name]:
            continue
        arr = _stack(results[name], key)
        mean, sd = arr.mean(axis=0), arr.std(axis=0)
        x = np.arange(1, arr.shape[1] + 1)
        ax.plot(x, mean, label=name, linewidth=1.8)
        ax.fill_between(x, mean - sd, mean + sd, alpha=0.15)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def make_plots(results, plots_dir, n_seeds):
    os.makedirs(plots_dir, exist_ok=True)
    _curve_plot(results, "train_loss", "Training loss (cross-entropy)",
                f"Training Loss vs Epochs (mean ± SD, {n_seeds} seeds)",
                os.path.join(plots_dir, "loss_vs_epochs.png"))
    _curve_plot(results, "val_accuracy", "Validation accuracy (%)",
                f"Validation Accuracy vs Epochs (mean ± SD, {n_seeds} seeds)",
                os.path.join(plots_dir, "accuracy_vs_epochs.png"))

    # time per epoch (bar chart)
    names = [n for n in OPTIMIZER_NAMES if results[n]]
    means, sds = [], []
    for n in names:
        per_seed = [np.mean(r["epoch_time"]) * 1000 for r in results[n]]
        means.append(np.mean(per_seed))
        sds.append(np.std(per_seed))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(names, means, yerr=sds, capsize=5)
    ax.set_xlabel("Optimizer")
    ax.set_ylabel("Mean time per epoch (ms)")
    ax.set_title(f"Training Time per Epoch (mean ± SD, {n_seeds} seeds)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "time_per_epoch.png"), dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------
def _pm(values, digits=3):
    return f"{np.mean(values):.{digits}f} ± {np.std(values):.{digits}f}"


def make_tables(results, lrs, tables_dir, run_config):
    os.makedirs(tables_dir, exist_ok=True)
    header = ["Optimizer", "LR", "Final train loss", "Final val loss",
              "Val accuracy (%)", "Test accuracy (%)", "Time/epoch (ms)"]
    rows = []
    for name in OPTIMIZER_NAMES:
        runs = results[name]
        if not runs:
            rows.append([name, lrs[name], "diverged", "-", "-", "-", "-"])
            continue
        rows.append([
            name, lrs[name],
            _pm([r["train_loss"][-1] for r in runs], 4),
            _pm([r["val_loss"][-1] for r in runs], 4),
            _pm([r["val_accuracy"][-1] for r in runs], 2),
            _pm([r["test_accuracy"] for r in runs], 2),
            _pm([np.mean(r["epoch_time"]) * 1000 for r in runs], 2),
        ])

    md = "| " + " | ".join(header) + " |\n"
    md += "|" + "|".join(["---"] * len(header)) + "|\n"
    for row in rows:
        md += "| " + " | ".join(str(c) for c in row) + " |\n"
    md += (f"\nValues are mean ± SD over seeds {run_config['seeds']}; "
           f"{run_config['epochs']} epochs, batch size {run_config['batch_size']}, "
           f"architecture {run_config['layer_dims']}, {run_config['activation']}.\n")
    with open(os.path.join(tables_dir, "comparison_table.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(tables_dir, "comparison_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    # raw per-epoch metrics (useful for the written analysis)
    with open(os.path.join(tables_dir, "epoch_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["optimizer", "seed_index", "epoch", "train_loss", "val_loss",
                    "val_accuracy", "epoch_time_s"])
        for name in OPTIMIZER_NAMES:
            for si, r in enumerate(results[name]):
                for e in range(len(r["train_loss"])):
                    w.writerow([name, si, e + 1, r["train_loss"][e], r["val_loss"][e],
                                r["val_accuracy"][e], r["epoch_time"][e]])

    with open(os.path.join(tables_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)
    print("\n" + md)


def save_lr_log(log_rows, tables_dir):
    os.makedirs(tables_dir, exist_ok=True)
    with open(os.path.join(tables_dir, "lr_tuning_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["optimizer", "lr", "final_val_loss",
                                          "final_val_accuracy", "diverged",
                                          "selected", "at_grid_edge"])
        w.writeheader()
        w.writerows(log_rows)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="PUSL2099 optimizer benchmark (Member 5)")
    p.add_argument("--dummy", action="store_true", help="use small dummy data (smoke test)")
    p.add_argument("--tune-lr", action="store_true", help="tune learning rates first")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--tune-epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    p.add_argument("--n-cities", type=int, default=20)
    p.add_argument("--n-instances", type=int, default=300)
    p.add_argument("--n-starts", type=int, default=1,
                   help="start cities per instance (more = more training rows)")
    p.add_argument("--mode", default="weighted", choices=["weighted", "euclidean"],
                   help="synthetic distance matrix type")
    p.add_argument("--label-method", default="nn", choices=["nn", "two_opt"],
                   help="reference tour that provides the labels")
    p.add_argument("--activation", default="relu", choices=["relu", "sigmoid"])
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    plots_dir = os.path.join(args.out_dir, "plots")
    tables_dir = os.path.join(args.out_dir, "tables")

    # ---- data and architecture
    if args.dummy:
        data = make_dummy_data(seed=42)
        n_classes = int(max(data[1].max(), data[3].max(), data[5].max())) + 1
        layer_dims = [data[0].shape[1], 32, 16, n_classes]
    else:
        data = load_real_data(args.n_cities, args.n_instances, data_seed=42,
                              n_starts=args.n_starts, mode=args.mode,
                              label_method=args.label_method)
        layer_dims = [data[0].shape[1], 64, 32, args.n_cities]

    print(f"Architecture: {layer_dims} | activation: {args.activation}")
    print(f"Train/Val/Test sizes: {len(data[0])}/{len(data[2])}/{len(data[4])}")

    # ---- learning rates
    if args.tune_lr:
        print(f"\nTuning learning rates (grid={LR_GRID}, {args.tune_epochs} epochs, "
              f"seed={args.seeds[0]}) ...")
        lrs, log_rows = tune_learning_rates(
            data, layer_dims, args.activation, args.tune_epochs,
            args.batch_size, args.seeds[0], LR_GRID)
        save_lr_log(log_rows, tables_dir)
        print("Selected learning rates:", lrs)
    else:
        lrs = dict(DEFAULT_LRS)
        print("\nUsing default learning rates:", lrs)

    # ---- final multi-seed runs
    print(f"\nRunning final benchmark ({args.epochs} epochs, batch {args.batch_size}, "
          f"seeds {args.seeds}) ...")
    results = run_benchmark(data, layer_dims, lrs, args.activation,
                            args.epochs, args.batch_size, args.seeds)

    run_config = {
        "layer_dims": layer_dims, "activation": args.activation,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "seeds": args.seeds, "learning_rates": lrs,
        "lr_tuned": bool(args.tune_lr),
        "lr_grid": list(LR_GRID) if args.tune_lr else None,
        "tune_epochs": args.tune_epochs if args.tune_lr else None,
        "dummy_data": bool(args.dummy),
    }
    make_tables(results, lrs, tables_dir, run_config)
    make_plots(results, plots_dir, len(args.seeds))
    print(f"Done. Plots -> {plots_dir}/   Tables -> {tables_dir}/")


if __name__ == "__main__":
    main()
