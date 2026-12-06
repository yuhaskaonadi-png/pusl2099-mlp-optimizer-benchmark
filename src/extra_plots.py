"""extra_plots.py - extra figures made from the saved CSV files (no re-training needed).

Run from the repo root:  python -m src.extra_plots
Creates in results/plots/:
  val_loss_vs_epochs.png, train_loss_log_vs_epochs.png, lr_sensitivity.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TABLES = "results/tables"
PLOTS = "results/plots"
ORDER = ["SGD", "SGDMomentum", "AdaGrad", "RMSprop", "Adam"]


def curve(df, col, ylabel, title, path, logy=False):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ORDER:
        g = df[df.optimizer == name].groupby("epoch")[col]
        m, s = g.mean(), g.std(ddof=0)
        ax.plot(m.index, m.values, label=name)
        ax.fill_between(m.index, m - s, m + s, alpha=0.15)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def lr_sensitivity(log, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ORDER:
        g = log[log.optimizer == name].sort_values("lr")
        ax.plot(g.lr, g.final_val_loss, marker="o", label=name)
        best = g.loc[g.final_val_loss.idxmin()]
        ax.scatter(
            [best.lr], [best.final_val_loss], s=120, facecolors="none", edgecolors="k"
        )
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate (log scale)")
    ax.set_ylabel("Validation loss after 20 tuning epochs")
    ax.set_title("Learning-rate sensitivity (circle = selected rate)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    os.makedirs(PLOTS, exist_ok=True)
    ep = pd.read_csv(f"{TABLES}/epoch_metrics.csv")
    lr = pd.read_csv(f"{TABLES}/lr_tuning_log.csv")
    curve(
        ep,
        "val_loss",
        "Validation loss (cross-entropy)",
        "Validation Loss vs Epochs (mean ± SD, 3 seeds)",
        f"{PLOTS}/val_loss_vs_epochs.png",
    )
    curve(
        ep,
        "train_loss",
        "Training loss (log scale)",
        "Training Loss vs Epochs, log scale (mean ± SD, 3 seeds)",
        f"{PLOTS}/train_loss_log_vs_epochs.png",
        logy=True,
    )
    lr_sensitivity(lr, f"{PLOTS}/lr_sensitivity.png")
    print("saved 3 figures to", PLOTS)


if __name__ == "__main__":
    main()
