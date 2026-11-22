# PUSL2099 Algorithms for Machine Learning: Coursework 1

## Intelligent Routing & Decision System: Multi-Optimizer MLP Benchmark

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![NumPy](https://img.shields.io/badge/built%20with-NumPy-013243)
![Status](https://img.shields.io/badge/status-in%20development-orange)

Group coursework for **PUSL2099 Algorithms for Machine Learning** (University of Plymouth / NSBM). Module Leader: Anton Jayakody.

We build a Multilayer Perceptron (MLP) decision block **from scratch in NumPy** and benchmark five optimization algorithms under identical conditions. We compare convergence behaviour, accuracy, runtime per epoch and algorithmic complexity.

> This is a private coursework repository. All core code in `src/` is our own work. Any external source and any AI tool use is cited or logged (see [Academic Integrity](#4-academic-integrity-and-fair-comparison-rules)).

---

## Table of Contents

1. [Project Overview](#1-project-overview-and-objectives)
2. [Team and Ownership](#2-team-and-ownership)
3. [Git Workflow](#3-git-workflow)
4. [Academic Integrity and Fair Comparison Rules](#4-academic-integrity-and-fair-comparison-rules)
5. [Repository Structure](#5-repository-structure)
6. [Agreed Code Interfaces](#6-agreed-code-interfaces)
7. [Setup and Execution](#7-setup-and-execution)
8. [Timeline and Milestones](#8-timeline-and-milestones)
9. [Open Questions](#9-open-questions-for-the-module-leader)

---

## 1. Project Overview and Objectives

**Core problem.** Given the dataset, find the best path that visits all cities once and returns to the starting city (Travelling Salesperson style). An MLP decision block learns which route or class a record should take, for example the next city to visit.

**Architecture** (fully connected MLP):

- **Input layer** matching the feature dimension (e.g. coordinates, unvisited-city mask, distance features).
- **Hidden layer(s)** (at least one) with a non-linear activation (ReLU or Sigmoid).
- **Output layer** with a numerically stable Softmax giving route decision probabilities.
- **Loss:** categorical cross-entropy.
- **Backpropagation:** analytic gradients, verified by a numerical gradient check.

**Optimizers compared:**

| # | Optimizer | Class name |
|---|---|---|
| 1 | Stochastic Gradient Descent | `SGD` |
| 2 | SGD with Momentum | `SGDMomentum` |
| 3 | AdaGrad | `AdaGrad` |
| 4 | RMSprop | `RMSprop` |
| 5 | Adam | `Adam` |

**Metrics collected per optimizer:**

- Training (and validation) loss per epoch
- Final classification accuracy (%) on the test/validation set
- Training time per epoch (wall-clock)
- Tour quality (tour length compared with a baseline), if used in the final design

**Charts:** combined *Loss vs Epochs* and *Accuracy vs Epochs* for all five optimizers.

> The module marks the logic and the analysis, not the highest accuracy. Document everything.

---

## 2. Team and Ownership

| # | Name | Role | Code | Report section (see `docs/report_template.md`) | Deliverable |
|---|---|---|---|---|---|
| 1 | [name] | Data Lead | `src/data.py` | A1 Problem Formulation, A1.3 Preprocessing, B2 Screenshots | Cleaning, synthetic generator, split, screenshots (small n and large n) |
| 2 | [name] | MLP Lead | `src/mlp.py` | A2.3 MLP Mathematical Model | Init, forward pass, activations, loss, backprop, gradient check |
| 3 | [name] | Optimizer Lead A | `src/optimizers/base.py`, `src/optimizers/sgd.py`, `src/train.py` | A2.4 / A3.2 (SGD, Momentum) | Base class, SGD, Momentum, shared training loop |
| 4 | [name] | Optimizer Lead B | `src/optimizers/adaptive.py` | A2.4 / A3.2 (AdaGrad, RMSprop, Adam) | AdaGrad, RMSprop, Adam, state buffers |
| 5 | [name] | Experiments Lead | `src/experiments.py` | A3 Results and Convergence Analysis | Runner, tables, combined plots |
| 6 | [name] | Theory and Report Lead | `tests/`, docs, repo maintenance | A2.1 Algorithm Justification, A4 Big-O (code Section C), B1, B3, final PDF | Big-O derivations, references, AI log, final compile and submission |

---

## 3. Git Workflow

1. **No direct commits to `main`.**
2. Each member works on their own branch:

| Member | Branch |
|---|---|
| 1 | `m1-data` |
| 2 | `m2-mlp` |
| 3 | `m3-sgd-loop` |
| 4 | `m4-adaptive-opt` |
| 5 | `m5-experiments` |
| 6 | `m6-report-docs` |

3. Merge into `main` only through a **Pull Request** reviewed by at least one other member.
4. Do not edit another member's files. If you find a bug, tell the owner or open an issue.
5. Commit small and often, with clear messages, for example `mlp: add softmax cross-entropy`. The history is evidence of individual contribution.
6. Before opening a PR: code runs, no stray files, comments and docstrings added.

---

## 4. Academic Integrity and Fair Comparison Rules

The assessment criteria state that higher accuracy does not earn higher marks. The application of the logic is what is evaluated. To keep the comparison scientifically valid, every experiment follows this **Controlled Comparison Protocol**:

- **Identical initial weights:** all five optimizers start from a clone of the same parameters (`model.clone_params()`).
- **Fixed random seeds:** one seed for data shuffling, weight initialisation and mini-batch generation.
- **Identical settings:** the same number of epochs `E` and the same batch size `B` for every optimizer.
- **Same data splits** for every run.
- **Fair tuning:** the learning-rate tuning method is the same for all optimizers and is recorded.

**Integrity rules:**

- All core implementations in `src/` must be our own work.
- Cite every external source (books, papers, websites, code) in `docs/references.md` using one style (Harvard).
- **AI tool log:** if any AI tool (ChatGPT, Gemini, Copilot, Claude, etc.) is used, record the **full prompt and full output** in `docs/ai_tool_log.md` at the time you use it.
- Uncited copied code or text is treated as plagiarism.

---

## 5. Repository Structure

```text
pusl2099-mlp-optimizer-benchmark/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   └── .gitkeep                      # raw and processed dataset files
├── src/
│   ├── __init__.py
│   ├── data.py                       # [M1] loading, synthetic TSP generator, scaling, splitting
│   ├── mlp.py                        # [M2] forward/backward pass, activations, cross-entropy loss
│   ├── train.py                      # [M3] shared training loop with per-epoch timing
│   ├── experiments.py                # [M5] benchmark runner, combined plots, table export
│   └── optimizers/
│       ├── __init__.py
│       ├── base.py                   # [M3] abstract Optimizer class
│       ├── sgd.py                    # [M3] SGD and SGDMomentum
│       └── adaptive.py               # [M4] AdaGrad, RMSprop, Adam
├── tests/                            # [M6 with owners] gradient check, optimizer unit tests
├── results/
│   ├── plots/                        # [M5] loss, accuracy and runtime charts
│   ├── tables/                       # [M5] summary tables (CSV, Markdown)
│   └── screenshots/                  # [M1] small-n and large-n evidence
└── docs/
    ├── report_template.md            # master report structure with owner tags
    ├── ai_tool_log.md                # AI usage log (prompts and full outputs)
    ├── references.md                 # Harvard-style references
    └── m6_drafts/
        ├── section_c_big_o_draft.md          # Big-O derivations (draft)
        └── algorithm_justification_draft.md  # problem and optimizer justification (draft)
```

---

## 6. Agreed Code Interfaces

Everyone codes against these signatures so the parts fit together. Change them only after telling the whole group.

```python
# src/data.py (M1)
def get_data(seed: int = 42):
    """Return X_train, y_train, X_val, y_val, X_test, y_test (NumPy arrays)."""

# src/mlp.py (M2)
class MLP:
    def __init__(self, layer_sizes, activation="relu", seed=42): ...
    def forward(self, X): ...              # returns class probabilities
    def loss(self, y_hat, y): ...          # categorical cross-entropy
    def backward(self, y): ...             # returns gradients dict, same keys as params
    def clone_params(self): ...            # deep copy of parameters
    def set_params(self, params): ...

# src/optimizers/base.py (M3)
class Optimizer:
    def update(self, params: dict, grads: dict) -> None: ...   # same for all 5 optimizers

# src/train.py (M3)
def train(model, optimizer, data, epochs, batch_size, seed):
    """Return per-epoch lists: train_loss, val_loss, val_accuracy, epoch_time."""
```

---

## 7. Setup and Execution

**Requirements:** Python 3.10 or higher and `pip`.

Suggested `requirements.txt`:

```text
numpy
matplotlib
pandas
pytest
```

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Run tests** (once modules exist):

```bash
pytest tests/
```

**Run the full benchmark** (after Members 1 to 5 finish their modules):

```bash
python -m src.experiments
```

Plots are saved to `results/plots/` and summary tables to `results/tables/`. A fixed seed means the same command gives the same results.

---

## 8. Timeline and Milestones

| Milestone | Date | Status | Description |
|---|---|---|---|
| Kickoff and scaffolding | Sun 22 Nov 2026 | Complete | Repo scaffolding, interfaces, report template, Big-O drafts |
| Build phase | 23 to 26 Nov | Pending | Data, MLP, 5 optimizers, training loop, experiment script, tests |
| **Checkpoint 1** | Fri 27 Nov | Pending | Full pipeline working end to end |
| Experiments | 28 to 30 Nov | Pending | Full runs, learning-rate tuning, final plots and tables, screenshots |
| **Checkpoint 2 (code freeze)** | Tue 1 Dec | Pending | Only bug fixes after this |
| Report integration | Thu 3 Dec | Pending | Everyone sends section text to Member 6 |
| Peer review | Fri 4 Dec | Pending | Cross-review, citation check, AI log audit |
| **Group submission target** | Sat 5 Dec | Pending | Final PDF uploaded to DLE |
| Buffer | 6 to 12 Dec | n/a | Emergency use only |
| Official deadline | 13 Dec 2026 | n/a | Confirm exact time on DLE |

---

## 9. Open Questions for the Module Leader

- How should the route (TSP) problem connect to the MLP classification network? Our current approach is to predict the next city and build the tour from the predictions.
- What should the "n=100 sorted output" and "n=100,000 runtime" screenshots show for this task?
- Exact deadline time, file format and word limit.
- How is the group mark adjusted for individual contribution?

Record the answers here once received.
