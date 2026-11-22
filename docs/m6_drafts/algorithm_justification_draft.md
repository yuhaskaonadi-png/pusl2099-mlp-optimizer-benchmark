# Part A (1.2): Algorithm Justification
## Formal Theoretical Justification of the Multilayer Perceptron Architecture & Multi-Optimizer Benchmark

> **Author / Maintainer:** Member 6 (Theory and Report Lead)  
> **Target Rubric Level:** Distinction (70%+) — *Exceptional academic analysis; deep critical evaluation of optimizer convergence & trade-offs.*  
> **Status:** Member 6 Reference Working Draft (to be reviewed, adapted, and integrated into the final report).

---

## 1. Algorithmic Justification of the Multilayer Perceptron (MLP) Decision Engine

The core operational objective of the Intelligent Routing & Decision System is to solve a spatial routing optimization problem—specifically, a Travelling Salesperson Problem (TSP) formulation, requiring a vehicle or autonomous agent to determine a closed tour that visits all $n$ cities exactly once and returns to the initial departure node while minimizing total path distance.

### 1.1 Combinatorial Intractability of Classical Exact Algorithms
In algorithmic graph theory, the symmetric and asymmetric Travelling Salesperson Problems are established to be $\mathcal{NP}$-hard (Karp, 1972). To appreciate the engineering justification of employing a machine learning decision block, one must evaluate the computational limits of classical deterministic algorithms:

1. **Exhaustive Enumeration (Brute-Force):**
   Evaluating all permutations of $n$ cities yields $(n-1)! / 2$ undirected Hamiltonian cycles. The time complexity is:
   $$T_{\text{brute}}(n) = \mathcal{O}(n!)$$
   For a modest problem instance of $n = 20$ cities, $(19)! / 2 \approx 6.08 \times 10^{16}$ tours. Even on a petascale supercomputer executing $10^{15}$ operations per second, this exhaustive search requires over 16 hours; for $n = 50$, $n!$ exceeds the number of atoms in the observable universe.
2. **Exact Dynamic Programming (Held-Karp Algorithm):**
   By decomposing the tour into sub-paths using Bellman-Held-Karp recurrence (Held and Karp, 1962), the search space is constrained to subsets of visited vertices:
   $$T_{\text{Held-Karp}}(n) = \mathcal{O}\left(n^2 2^n\right), \quad S_{\text{Held-Karp}}(n) = \mathcal{O}\left(n 2^n\right)$$
   While substantially faster than $\mathcal{O}(n!)$, exponential scaling in time and memory renders Held-Karp intractable for real-time systems where $n > 30$.

### 1.2 The MLP as a Constant-Time Learned Decision Policy
To circumvent combinatorial intractability, modern intelligent systems formulate the routing task as a sequential decision process where a parametrized function approximator acts as a **learned constructive policy** `[LINK TO M1 PROBLEM FORMULATION]`. At each step $t \in \{1, \dots, n\}$, the state representation vector $x_t \in \mathbb{R}^d$ (encoding the current city coordinates, pairwise Euclidean distances to other nodes, and a binary mask of unvisited cities) is mapped directly to a probability distribution over valid destination cities.

The selection of a Multilayer Perceptron (MLP) classification network is theoretically grounded by:
- **The Universal Approximation Theorem:**
  As proven by Cybenko (1989) for sigmoidal activations and Hornik (1991) for arbitrary continuous squashing functions, a feedforward neural network featuring at least one hidden layer containing a finite number of neurons can approximate any continuous Borel-measurable function $f: \mathbb{R}^d \to \mathbb{R}^K$ on compact subsets to arbitrary precision $\epsilon > 0$.
- **Real-Time Operational Latency:**
  During online inference, selecting the next destination requires solely a single forward propagation pass:
  $$T_{\text{inference}} = \mathcal{O}(P)$$
  where $P$ is the total number of network parameters (a constant independent of $n$ once the architecture is fixed). This transitions the routing decision from an exponential-time bottleneck to an ultra-fast, predictable $\mathcal{O}(P)$ matrix-vector routine, making it suitable for high-throughput dispatch systems.
- **Support for Synthetic Data & Hypothesis Testing:**
  As explicitly permitted in the coursework specification, synthetic spatial instances can be dynamically generated across various scales ($n=100$ to $n=100,000$). This allows rigorous empirical hypothesis testing regarding whether the MLP can effectively generalize decision boundaries from synthetic teacher heuristics (such as 2-opt or Nearest Neighbour tours).

### 1.3 Critical Evaluation & Inherent Limitations of the MLP Approach
A comprehensive academic evaluation must critically delineate the trade-offs of using an MLP for combinatorial routing:
1. **Lack of Global Optimality Guarantees:**
   Unlike integer linear programming (e.g., Dantzig-Fulkerson-Johnson formulations) or branch-and-cut algorithms, an MLP is a statistical heuristic. It outputs conditional probabilities $\hat{y} = P(c_{next} \mid x_{curr})$, which may yield locally greedy, sub-optimal paths or become trapped in topological dead-ends if invalid cities are not strictly masked out.
2. **Feature Representation Sensitivity:**
   MLPs lack inductive spatial biases (such as translational invariance in CNNs or permutation equivariance in Graph Neural Networks). Consequently, the decision quality is heavily dependent on Member 1's feature engineering—specifically, appropriate coordinate normalization and structured binary masking of unvisited nodes.
3. **Class Imbalance & Horizon Effects:**
   As the tour progresses and the set of remaining unvisited cities diminishes, the effective output action space shrinks, introducing non-stationarity in the label distributions across sequential decision steps.

---

## 2. Theoretical Justification for Benchmarking the Five Optimizers

Training deep neural networks requires minimizing an empirical risk objective:
$$\min_{\theta \in \mathbb{R}^P} \mathcal{L}(\theta) = \frac{1}{N} \sum_{i=1}^N \ell\left(f(x_i; \theta), y_i\right)$$

The loss landscape $\mathcal{L}(\theta)$ of an MLP with non-linear activation functions is non-convex, non-linear, and characterized by pathological curvature (anisotropic ravines), high-dimensional saddle points, and stochastic gradient noise introduced by mini-batch sampling. The selection of the five benchmarked algorithms represents an evolutionary progression in first-order optimization theory:

```mermaid
flowchart LR
    SGD["1. Standard SGD\n(Robbins & Monro, 1951)\nBaseline First-Order"] --> SGDM["2. SGD + Momentum\n(Polyak, 1964)\nDampens Ravine Oscillations"]
    SGDM --> AdaGrad["3. AdaGrad\n(Duchi et al., 2011)\nCoordinate-Wise Historical Scaling"]
    AdaGrad --> RMSprop["4. RMSprop\n(Tieleman & Hinton, 2012)\nExponential Moving Average"]
    RMSprop --> Adam["5. Adam\n(Kingma & Ba, 2015)\nHybrid EMA Moments + Bias Correction"]
```

### 2.1 Baseline Stochastic Gradient Descent (SGD)
- **Mathematical Form:** $\theta_{t+1} = \theta_t - \eta g_t$.
- **Theoretical Role:** Established by Robbins and Monro (1951), SGD provides the fundamental baseline for all gradient-based stochastic approximation.
- **Failure Mode in Deep Architectures:** SGD uses a single, global scalar learning rate $\eta$ across all $P$ coordinates. In regions where the Hessian matrix $\nabla^2 \mathcal{L}(\theta)$ has a large condition number $\kappa = \lambda_{\max} / \lambda_{\min} \gg 1$ (ill-conditioned ravines), the gradient vector points almost perpendicularly to the direction of the minimum. Consequently, SGD oscillates wildly across the steep canyon walls while making frustratingly slow progress along the valley floor.

### 2.2 Stochastic Gradient Descent with Classical Momentum
- **Mathematical Form:** $v_{t+1} = \beta v_t + \eta g_t, \quad \theta_{t+1} = \theta_t - v_{t+1}$.
- **Theoretical Role:** Polyak's Heavy Ball method (Polyak, 1964; Qian, 1999) models optimization as a physical particle with mass moving in a potential field.
- **Curvature Mitigation:** The velocity accumulator $v_t$ calculates an exponentially weighted sum of past gradients. In directions where gradients repeatedly change sign (oscillations across ravine walls), the terms cancel out:
  $$\sum_{\tau=0}^t \beta^{t-\tau} g_\tau \to 0$$
  Conversely, along the low-curvature valley direction where gradients consistently align, the momentum vectors constructively reinforce each other, accelerating descent by an effective factor of $\frac{1}{1 - \beta}$ (typically $10\times$ speedup when $\beta = 0.9$).

### 2.3 AdaGrad (Adaptive Gradient Algorithm)
- **Mathematical Form:** $G_{t+1} = G_t + g_t \odot g_t, \quad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{G_{t+1}} + \epsilon} \odot g_t$.
- **Theoretical Role:** Introduced by Duchi, Hazan, and Singer (2011) to resolve the limitation of isotropic step sizes by tailoring the learning rate individually to each parameter based on historical gradient geometry.
- **Advantage & Fatal Flaw:** Frequently updated parameters experience large cumulative gradient norms $G_{t,j}$, dampening their effective step size, whereas infrequently activated parameters retain higher learning rates. However, because $g_{t,j}^2 \ge 0$, $G_t$ accumulates monotonically without bound ($G_{t+1} \ge G_t$). As $t \to \infty$, the effective step size $\frac{\eta}{\sqrt{G_t} + \epsilon} \to 0$, causing the algorithm to prematurely freeze learning before reaching a satisfactory local minimum on deep neural architectures.

### 2.4 RMSprop (Root Mean Squared Propagation)
- **Mathematical Form:** $v_{t+1} = \beta v_t + (1 - \beta) g_t \odot g_t, \quad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{v_{t+1}} + \epsilon} \odot g_t$.
- **Theoretical Role:** Proposed informally by Tieleman and Hinton (2012) specifically to rectify AdaGrad’s premature convergence problem on non-convex surfaces.
- **Mechanism:** By replacing the monotonic sum with an Exponentially Weighted Moving Average (EWMA), RMSprop introduces a finite "memory horizon" governed by $\frac{1}{1 - \beta}$. This allows the scale estimate $v_{t+1}$ to adjust dynamically to the current local curvature of the loss surface rather than being penalized by distant historical gradients, enabling sustained learning throughout extended training regimes.

### 2.5 Adam (Adaptive Moment Estimation)
- **Mathematical Form:**
  $$m_{t+1} = \beta_1 m_t + (1 - \beta_1) g_t, \quad v_{t+1} = \beta_2 v_t + (1 - \beta_2) g_t^2$$
  $$\hat{m}_{t+1} = \frac{m_{t+1}}{1 - \beta_1^{t+1}}, \quad \hat{v}_{t+1} = \frac{v_{t+1}}{1 - \beta_2^{t+1}}, \quad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_{t+1}} + \epsilon} \odot \hat{m}_{t+1}$$
- **Theoretical Role:** Synthesized by Kingma and Ba (2015), Adam unifies the variance-reduction and directional persistence of Momentum (first moment $m_t$) with the coordinate-wise curvature scaling of RMSprop (second uncentered moment $v_t$).
- **Theoretical Elegance of Bias Correction:** When moment vectors are initialized to zero ($m_0 = \mathbf{0}, v_0 = \mathbf{0}$), early estimates are heavily biased toward zero, particularly when $\beta_1, \beta_2 \approx 1$. Kingma and Ba derived analytical finite-sample correction terms:
  $$\mathbb{E}[m_t] = \mathbb{E}\left[(1 - \beta_1) \sum_{i=1}^t \beta_1^{t-i} g_i\right] = g \cdot (1 - \beta_1^t) \implies \mathbb{E}\left[\frac{m_t}{1 - \beta_1^t}\right] = g$$
  This analytical correction prevents severe initial parameter stagnation, providing smooth, robust convergence across hyperparameter configurations.

---

## 3. Methodological Integration & Empirical Expectations

By benchmarking all five algorithms under strictly identical conditions (identical weight initializations, batch sizes, and dataset splits):
- We isolate the mathematical properties of each update rule from initialization noise.
- We directly examine how theoretical mechanics (momentum acceleration, coordinate scaling, and moment bias correction) manifest empirically in training loss decay, validation generalization, and wall-clock execution time.
- `[LINK TO M5 EMPIRICAL CURVES]` — Member 5’s plotted curves in Section B will be evaluated directly against these theoretical predictions to determine whether empirical observations align with first-order optimization theory.
