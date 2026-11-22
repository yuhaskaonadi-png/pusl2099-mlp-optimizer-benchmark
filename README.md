# PUSL2099 – Algorithms for Machine Learning (Coursework 1)
## Intelligent Routing & Decision System: Multi-Optimizer MLP Benchmark

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/Academic-Coursework-lightgrey.svg)]()
[![Target Grade](https://img.shields.io/badge/Target-Distinction%20(70%2B)-success.svg)]()

This repository contains the collaborative codebase and report documentation for **PUSL2099 Coursework 1** (Algorithms for Machine Learning, University of Plymouth / NSBM, Module Leader: Anton Jayakody).

The project develops an **Intelligent Routing & Decision System** using a **Multilayer Perceptron (MLP)** built purely from scratch (NumPy). It benchmarks five fundamental optimization algorithms across identical experimental conditions to critically evaluate convergence behavior, runtime characteristics, and algorithmic complexity.

---

## 1. Project Overview & Objectives

- **Core Problem:** Given a spatial routing / Travelling Salesperson (TSP) instance, learn a decision policy that selects the optimal sequence of paths to visit all cities and return to the origin city.
- **Architectural Implementation:** Fully connected Multilayer Perceptron classification network featuring:
  - Input Layer matching feature dimensions (spatial coordinates, unvisited city masks, distance vectors).
  - Non-linear hidden layer(s) with activation functions (ReLU or Sigmoid).
  - Output Layer producing routing decision probabilities via numerically stable Softmax.
  - Analytic backpropagation computing exact parameter gradients.
- **Multi-Optimizer Comparative Benchmark:**
  1. Standard Stochastic Gradient Descent (**SGD**)
  2. Stochastic Gradient Descent with Momentum (**SGDMomentum**)
  3. Adaptive Gradient Algorithm (**AdaGrad**)
  4. Root Mean Squared Propagation (**RMSprop**)
  5. Adaptive Moment Estimation (**Adam**)
- **Empirical Metrics:**
  - Training and validation loss convergence curves over $N$ epochs.
  - Final decision classification success rate (test/validation accuracy %).
  - Training execution time per epoch (high-resolution wall-clock profiling).

---

## 2. Team Member Ownership & Deliverable Matrix

| Member | Primary Role | Code Ownership | Report Section Ownership | Checkpoint / Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **Member 1** | Data Lead | `src/data.py` | Part A (1.1 Problem Formulation), Appendix 2 (Screenshots) | Data cleaning, synthetic generator, split logic, test screenshots ($n=100$, $n=100,000$) |
| **Member 2** | MLP Lead | `src/mlp.py` | Section A (MLP Mathematical Model & Backprop) | Weight init, forward pass, activation, loss, analytic backprop, gradient checks |
| **Member 3** | Optimizer Lead A | `src/optimizers/base.py`, `src/optimizers/sgd.py`, `src/train.py` | Section B (SGD & Momentum theory & analysis) | Base optimizer class, SGD, SGDMomentum, shared fair training loop |
| **Member 4** | Optimizer Lead B | `src/optimizers/adaptive.py` | Section B (AdaGrad, RMSprop, Adam theory & analysis) | AdaGrad, RMSprop, Adam implementations, state buffers |
| **Member 5** | Experiments Lead | `src/experiments.py` | Section B (Comparison table, combined plots, convergence discussion) | Automated test runner, table exporter, combined Loss & Accuracy curves |
| **Member 6** | Theory & Report Lead | Repo scaffolding, tests, docs maintenance | Section C (Big-O Complexity), 1.2 (Algorithm Justification), Appendices, Final PDF | Formal Big-O time/space derivations, justification draft, AI log & references curation, final compilation |

---

## 3. Git Branching Workflow & Collaboration Protocol

To prevent merge conflicts and preserve an auditable git commit history:
- **Direct commits to `main` are strictly forbidden.**
- Each member works exclusively on their designated feature branch:
  - `m1-data` (Member 1)
  - `m2-mlp` (Member 2)
  - `m3-sgd-loop` (Member 3)
  - `m4-adaptive-opt` (Member 4)
  - `m5-experiments` (Member 5)
  - `m6-report-docs` (Member 6)
- **Pull Request (PR) Policy:**
  - Merge into `main` only via Pull Request.
  - A PR must pass review from at least one peer member before merging.
  - Do not overwrite other members' files.

---

## 4. Academic Integrity & Scientific Rigor (Fair Comparison Rules)

As established in the coursework assessment criteria (Table 1):
> **"Higher accuracy of the MLP will not result in higher marks. The fundamental application of the logic behind the work will be ultimately evaluated."**

To maintain scientific validity across optimizer evaluations, all experiments must adhere to the **Controlled Comparison Protocol**:
1. **Identical Initial Weights:** All 5 optimizers must start optimization from an identical cloned parameter dictionary (`model.clone_params()`).
2. **Fixed Random Seeds:** Use fixed random seeds across dataset shuffling, weight initialization, and mini-batch generation.
3. **Identical Epoch Counts & Batch Sizes:** Benchmarks must be executed with the exact same epoch count ($E$) and mini-batch size ($B$).
4. **AI Tool Transparency:** If any AI tool (ChatGPT, Gemini, Copilot, Claude) is used for debugging, code generation, or mathematical derivation, every prompt and full output must be logged in `docs/ai_tool_log.md`.
5. **Original Core Implementation:** All core algorithm implementations (`src/`) must be demonstrably the students' own work.

---

## 5. Repository Structure

```text
pusl2099-mlp-optimizer-benchmark/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   └── .gitkeep                     <- Raw and processed dataset files
├── src/
│   ├── __init__.py
│   ├── data.py                      <- [M1] Data ingestion, synthetic TSP generator, scaling, splitting
│   ├── mlp.py                       <- [M2] MLP forward/backward pass, activations, cross-entropy loss
│   ├── train.py                     <- [M3] Controlled shared training loop with per-epoch profiling
│   ├── experiments.py               <- [M5] Benchmark coordinator, combined plotting, table export
│   └── optimizers/
│       ├── __init__.py
│       ├── base.py                  <- [M3] Base Optimizer abstract class
│       ├── sgd.py                   <- [M3] SGD and SGD with Momentum
│       └── adaptive.py              <- [M4] AdaGrad, RMSprop, and Adam
├── results/
│   ├── plots/                       <- [M5] Generated loss, accuracy, and runtime charts
│   ├── tables/                      <- [M5] Exported summary comparison tables (CSV, Markdown)
│   └── screenshots/                 <- [M1] Small-n and large-n execution evidence screenshots
└── docs/
    ├── report_template.md           <- Master academic report structure with member ownership tags
    ├── ai_tool_log.md               <- Academic integrity AI usage log
    ├── references.md                <- Harvard-style academic reference library
    └── m6_drafts/
        ├── section_c_big_o_draft.md <- Distinction-level theoretical Big-O derivations
        └── algorithm_justification_draft.md <- Distinction-level problem & optimizer justification
```

---

## 6. Environment Setup & Execution

### 6.1 Prerequisites
- Python 3.10 or higher.
- `pip` package manager.

### 6.2 Virtual Environment Setup

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**On Linux / macOS (Bash):**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 6.3 Running Experiments (Post Implementation)
Once Members 1–5 have implemented their modules, execute the benchmarking suite:
```bash
python -m src.experiments
```
Figures will be exported to `results/plots/` and metric summaries to `results/tables/`.

---

## 7. Submission Timeline & Key Milestones

| Milestone | Target Date | Status | Description |
| :--- | :--- | :--- | :--- |
| **Kickoff & Scaffolding** | Sun 22 Nov 2026 | **Complete** | Repo scaffolding, API contracts, report template & Big-O drafts |
| **Checkpoint 1** | Fri 27 Nov 2026 | Pending | Full pipeline integration (Data + MLP + 5 Optimizers + Loop) |
| **Checkpoint 2 (Code Freeze)**| Tue 1 Dec 2026 | Pending | Strict code freeze; final empirical plots, tables & screenshots |
| **Draft Report Integration** | Thu 3 Dec 2026 | Pending | All members submit section text to Member 6 |
| **Peer Review** | Fri 4 Dec 2026 | Pending | Cross-member peer reviews, citation checks & AI log audit |
| **Final Submission** | Sat 5 Dec 2026 | Pending | Final compiled PDF uploaded to DLE before official deadline |
