# PUSL2099 – Algorithms for Machine Learning
# Coursework 1: Intelligent Routing & Decision System
## Multi-Optimizer Benchmark on Multilayer Perceptron

---

### Title Page Information
- **Module:** PUSL2099 – Algorithms for Machine Learning (C1)
- **Institution:** NSBM Green University / University of Plymouth
- **Module Leader:** Anton Jayakody
- **Submission Date:** [Insert Date, e.g., 5 December 2026]
- **Group Members & Student IDs:**
  1. Member 1: `[Name]` — Student ID: `[ID]` (Role: Data Lead)
  2. Member 2: `[Name]` — Student ID: `[ID]` (Role: MLP Lead)
  3. Member 3: `[Name]` — Student ID: `[ID]` (Role: Optimizer Lead A)
  4. Member 4: `[Name]` — Student ID: `[ID]` (Role: Optimizer Lead B)
  5. Member 5: `[Name]` — Student ID: `[ID]` (Role: Experiments Lead)
  6. Member 6: `[Name]` — Student ID: `[ID]` (Role: Theory and Report Lead)

---

## Executive Summary / Abstract `[All Members / Member 6 Lead]`
*Provide a concise 200–250 word summary covering the problem domain, the MLP architecture, the 5 benchmarking optimizers, key empirical findings, and primary conclusions.*

---

# Part A: Justification & Analysis

## 1.1 Problem Formulation `[Owner: Member 1]`
*Guideline requirement: Define the input, output, and constraints of the identified problem.*
- **Problem Statement:** Travelling Salesperson Problem (TSP) / Intelligent Routing formulation. The objective is to identify an optimal or near-optimal Hamiltonian tour visiting a given set of cities exactly once and returning to the starting point.
- **Input Representation:**
  - Spatial coordinates: $C = \{c_1, c_2, \dots, c_n\} \subset \mathbb{R}^2$ or pairwise Euclidean distance matrix $D \in \mathbb{R}^{n \times n}$.
  - Current tour state: Current city index $c_{curr} \in \{1, \dots, n\}$.
  - Dynamic visitation state: Binary visitation mask $M \in \{0, 1\}^n$, where $M_i = 1$ if city $i$ has been visited, and $0$ otherwise.
  - Flattened/concatenated feature vector: $x \in \mathbb{R}^d$ input to the MLP decision block.
- **Output Definition:**
  - Probability distribution over candidate next cities: $\hat{y} = \text{Softmax}(z^{[L]}) \in \mathbb{R}^n$.
  - Discrete decision selection: Next city index $c_{next} = \arg\max_{j \in \{i \mid M_i = 0\}} \hat{y}_j$.
- **Hard Constraints:**
  1. *Hamiltonian Cycle Property:* Every city $c_i \in C$ must be visited exactly once.
  2. *Origin Return Constraint:* The final step must return to the tour origin ($c_{end} = c_{start}$).
  3. *Non-Reactivity / Masking Constraint:* A transition cannot select an already visited node ($M_i = 0$ is required for valid candidate destinations).
  4. *Deterministic Distance Evaluation:* The overall tour cost $J = \sum_{t=1}^{n-1} \|c_{\pi(t)} - c_{\pi(t+1)}\|_2 + \|c_{\pi(n)} - c_{\pi(1)}\|_2$ is minimized.
- *Insert notes on synthetic data generation, sample sizes ($n=100$, $n=100,000$), and hypothesis testing.*

---

## 1.2 Algorithm Justification `[Owner: Member 6]`
*Guideline requirement: Formally justify your choice of algorithm.*
- *(Reference Draft available in `docs/m6_drafts/algorithm_justification_draft.md`)*
- **Theoretical Justification of MLP Decision Block:**
  - Contrast exact combinatorial methods (Brute force $O(n!)$, Held-Karp Dynamic Programming $O(n^2 2^n)$) with learned constructive heuristic inference ($O(P)$ forward pass).
  - Universal Approximation Theorem (Hornik 1989; Cybenko 1989) justifying non-linear mapping from high-dimensional spatial states to path routing decisions.
- **Critical Evaluation of Limitations & Inductive Biases:**
  - Statistical approximation vs. guaranteed optimality bounds; handling combinatorial state explosion; feature normalization requirements.
- **Theoretical Justification of Optimizer Progression:**
  - Mathematical rationale for selecting SGD $\rightarrow$ SGDMomentum $\rightarrow$ AdaGrad $\rightarrow$ RMSprop $\rightarrow$ Adam.
  - Mitigating ill-conditioned Hessian curvature, gradient stochasticity, and anisotropic error surfaces.
- *`[LINK TO M1 PROBLEM FORMULATION]` & `[LINK TO M5 EMPIRICAL CURVES]`*

---

# Technical Sections & Source Code Analysis

## Section A: System Formulation & MLP Architecture `[Owners: Member 1 & Member 2]`
*Guideline requirement: Mathematical model of the MLP decision block, loss functions, and dataset feature preprocessing details.*

### A.1 Feature Preprocessing Pipeline `[Owner: Member 1]`
- Dataset inspection: Missing values, feature dimensions, coordinate ranges.
- Feature scaling & normalization (Z-score standardization vs. Min-Max scaling).
- Data leakage prevention: Computing normalization parameters $(\mu, \sigma)$ strictly on $X_{train}$ and applying them to $X_{val}$ and $X_{test}$.
- Data splitting strategy (70% Train, 15% Validation, 15% Test) with fixed random seed.
- Synthetic TSP data generation methodology.

### A.2 Mathematical Model of the MLP `[Owner: Member 2]`
- Network architecture topology: Input layer $n_0 = d$, hidden layers $n_1, \dots, n_{L-1}$, output layer $n_L = K$.
- Forward propagation equations:
  $$Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}, \quad A^{[l]} = \sigma(Z^{[l]})$$
- Hidden activation function definitions (mathematical formulas and first derivatives):
  - Rectified Linear Unit (ReLU): $\sigma(z) = \max(0, z), \quad \sigma'(z) = \mathbf{1}_{z > 0}$
  - Sigmoid: $\sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z)(1 - \sigma(z))$
- Output layer: Numerically stable Softmax:
  $$A_k^{[L]} = \frac{\exp(Z_k^{[L]} - \max_j Z_j^{[L]})}{\sum_{m=1}^K \exp(Z_m^{[L]} - \max_j Z_j^{[L]})}$$
- Loss Function: Categorical Cross-Entropy with numerical smoothing ($\epsilon = 10^{-15}$):
  $$\mathcal{L} = -\frac{1}{B} \sum_{i=1}^B \sum_{k=1}^K Y_{ik} \log(A_{ik}^{[L]} + \epsilon)$$
- Weight Initialization strategy: He (Kaiming) initialization for ReLU; Glorot (Xavier) initialization for Sigmoid.
- Analytic Backpropagation Derivation:
  - Output error delta: $\delta^{[L]} = A^{[L]} - Y$
  - Parameter gradients: $\frac{\partial \mathcal{L}}{\partial W^{[l]}} = \frac{1}{B} (A^{[l-1]})^T \delta^{[l]}, \quad \frac{\partial \mathcal{L}}{\partial b^{[l]}} = \frac{1}{B} \sum_{i=1}^B \delta_i^{[l]}$
  - Upstream backpropagation error: $\delta^{[l-1]} = (\delta^{[l]} (W^{[l]})^T) \odot \sigma'(Z^{[l-1]})$
- Numerical Gradient Checking verification evidence.

---

## Section B: Optimizer Comparative Evaluation `[Owners: Member 3, Member 4, Member 5]`
*Guideline requirement: Empirical charts, accuracy/success rate comparison tables, and detailed analysis of convergence behavior across SGD, Adam, RMSprop, AdaGrad.*

### B.1 Mathematical Formulation of Benchmarked Optimizers `[Owners: Member 3 & Member 4]`
- **Standard Stochastic Gradient Descent (SGD) `[M3]`:**
  $$\theta_{t+1} = \theta_t - \eta g_t$$
- **SGD with Classical Momentum `[M3]`:**
  $$v_{t+1} = \beta v_t + g_t, \quad \theta_{t+1} = \theta_t - \eta v_{t+1}$$
- **AdaGrad (Adaptive Gradient Algorithm) `[M4]`:**
  $$G_{t+1} = G_t + g_t \odot g_t, \quad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{G_{t+1}} + \epsilon} \odot g_t$$
- **RMSprop (Root Mean Squared Propagation) `[M4]`:**
  $$v_{t+1} = \beta v_t + (1 - \beta) g_t \odot g_t, \quad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{v_{t+1}} + \epsilon} \odot g_t$$
- **Adam (Adaptive Moment Estimation) `[M4]`:**
  $$m_{t+1} = \beta_1 m_t + (1 - \beta_1) g_t, \quad v_{t+1} = \beta_2 v_t + (1 - \beta_2) g_t \odot g_t$$
  $$\hat{m}_{t+1} = \frac{m_{t+1}}{1 - \beta_1^{t+1}}, \quad \hat{v}_{t+1} = \frac{v_{t+1}}{1 - \beta_2^{t+1}}, \quad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_{t+1}} + \epsilon} \odot \hat{m}_{t+1}$$

### B.2 Experimental Setup & Controlled Fairness Protocol `[Owner: Member 5]`
- Identical hyperparameters: Epochs ($E$), mini-batch size ($B$), seed ($42$).
- Cloning identical baseline weights: `model.clone_params()`.
- Learning rate tuning procedure and recorded grid values.

### B.3 Empirical Results: Summary Comparison Table `[Owner: Member 5]`
*Insert table generated from `results/tables/comparison_table.csv`:*

| Optimizer | Final Train Loss | Final Val Loss | Final Train Acc (%) | Final Val Acc (%) | Avg Time/Epoch (s) | Total Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SGD** | `[data]` | `[data]` | `[data]` | `[data]` | `[data]` | `[data]` |
| **SGD with Momentum** | `[data]` | `[data]` | `[data]` | `[data]` | `[data]` | `[data]` |
| **AdaGrad** | `[data]` | `[data]` | `[data]` | `[data]` | `[data]` | `[data]` |
| **RMSprop** | `[data]` | `[data]` | `[data]` | `[data]` | `[data]` | `[data]` |
| **Adam** | `[data]` | `[data]` | `[data]` | `[data]` | `[data]` | `[data]` |

### B.4 Comparative Charts `[Owner: Member 5]`
- Figure 1: Combined Loss vs. Epochs (Training & Validation curves across all 5 optimizers).
- Figure 2: Combined Decision Success Rate (Accuracy %) vs. Epochs.
- Figure 3: Wall-clock execution time per epoch comparison.

### B.5 Deep Critical Convergence & Trade-Off Analysis `[Owners: Member 5, with M3 & M4]`
*Targeting Distinction criteria: connect update equations to observed empirical curves.*
- Analysis of SGD oscillations and step-size limitations on ravines.
- Momentum acceleration: velocity accumulation and dampening of high-frequency noise.
- AdaGrad: Early rapid descent followed by premature freezing due to monotonic accumulation of $G_t$.
- RMSprop: Effective adaptation under non-stationary gradients via exponential moving average.
- Adam: Synergistic convergence speed, transient stability from bias correction, and sensitivity to hyperparameter tuning.

---

## Section C: Algorithmic & Time Complexity Analysis `[Owner: Member 6]`
*Guideline requirement: Formal Big-O analysis of forward pass, backward pass (Backpropagation), and per-parameter weight updates for each optimizer.*
- *(Reference Draft available in `docs/m6_drafts/section_c_big_o_draft.md`)*
- Complete asymptotic derivations for:
  - C.1 Forward pass time and peak memory complexity.
  - C.2 Backward pass (Backpropagation) time and space complexity with FLOP breakdown.
  - C.3 Per-parameter optimizer update time and auxiliary memory state requirements.
  - C.4 Theoretical vs. Empirical runtime comparison and constant-factor latency profiling.

---

# References `[Harvard Style – Member 6 Lead / All Members]`
*Foundational citations compiled in `docs/references.md`.*

---

# Part B: Appendices

## Appendix 1: Full Source Code (Inline) `[Owner: Member 6]`
*To be inserted following Code Freeze (Tue 1 Dec 2026).*
- A1.1 `src/data.py`
- A1.2 `src/mlp.py`
- A1.3 `src/optimizers/base.py`
- A1.4 `src/optimizers/sgd.py`
- A1.5 `src/optimizers/adaptive.py`
- A1.6 `src/train.py`
- A1.7 `src/experiments.py`

## Appendix 2: Screenshot Evidence `[Owner: Member 1]`
*Guideline requirement: Include screenshots showing the final sorted output for a small, representative input (e.g., n=100) to prove correctness, and screenshots of your runtime environment (e.g., console output showing the elapsed time for n=100,000).*
- **A2.1 Small-scale representative test ($n=100$):**
  - Screenshot of console output verifying correct path / classification output and loss reduction.
  - `![Small n=100 Execution Screenshot](../results/screenshots/screenshot_n100_correctness.png)`
- **A2.2 Large-scale runtime test ($n=100,000$):**
  - Screenshot of console output displaying total elapsed execution time and memory profile.
  - `![Large n=100000 Runtime Screenshot](../results/screenshots/screenshot_n100000_runtime.png)`

## Appendix 3: AI Tool Use Log `[All Members / Member 6 Lead]`
*Guideline requirement: Include all prompts used and the full output received for each prompt.*
- Full log maintained dynamically in `docs/ai_tool_log.md`.
