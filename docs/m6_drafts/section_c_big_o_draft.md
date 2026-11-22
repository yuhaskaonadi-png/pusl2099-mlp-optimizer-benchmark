# Section C: Algorithmic & Time Complexity Analysis
## Theoretical Derivations of Forward Propagation, Backpropagation, and Multi-Optimizer Updates

> **Author / Maintainer:** Member 6 (Theory and Report Lead)  
> **Target Rubric Level:** Distinction (70%+) — *Exceptional academic analysis; deep critical evaluation of optimizer convergence & trade-offs; rigorous time and space complexity.*  
> **Status:** Member 6 Reference Working Draft (to be reviewed, verified, and personalized for the final report).

---

## 1. Mathematical Notation & Parameter Formulation

To ensure mathematical precision and consistency throughout this analysis, we define the following symbolic conventions:

| Symbol | Mathematical Definition | Domain / Dimensionality |
| :--- | :--- | :--- |
| $N$ | Total number of training samples in the dataset | $N \in \mathbb{N}^+$ |
| $B$ | Mini-batch size per optimization step | $B \in \mathbb{N}^+, \quad 1 \le B \le N$ |
| $E$ | Total number of training epochs | $E \in \mathbb{N}^+$ |
| $L$ | Total number of parametrized layers (depth of network) | $L \in \mathbb{N}^+$ |
| $l$ | Layer index, where $l=0$ is the input and $l=L$ is the output | $l \in \{0, 1, \dots, L\}$ |
| $n_l$ | Number of neurons (units) in layer $l$ ($n_0 = d$ input features, $n_L = K$ output classes) | $n_l \in \mathbb{N}^+$ |
| $W^{[l]}$ | Weight matrix connecting layer $l-1$ to layer $l$ | $W^{[l]} \in \mathbb{R}^{n_{l-1} \times n_l}$ |
| $b^{[l]}$ | Bias row vector for layer $l$ | $b^{[l]} \in \mathbb{R}^{1 \times n_l}$ |
| $Z^{[l]}$ | Linear pre-activation tensor for layer $l$ over a batch | $Z^{[l]} \in \mathbb{R}^{B \times n_l}$ |
| $A^{[l]}$ | Post-activation tensor for layer $l$ ($A^{[0]} = X \in \mathbb{R}^{B \times n_0}$) | $A^{[l]} \in \mathbb{R}^{B \times n_l}$ |
| $\delta^{[l]}$ | Error sensitivity vector/matrix ($\frac{\partial \mathcal{L}}{\partial Z^{[l]}}$) at layer $l$ | $\delta^{[l]} \in \mathbb{R}^{B \times n_l}$ |
| $P$ | Total number of trainable scalar parameters (weights and biases) | $P = \sum_{l=1}^{L} (n_{l-1} n_l + n_l)$ |

The total count of trainable parameters across all $L$ layers is:
$$P = \sum_{l=1}^{L} \left( n_{l-1} n_l + n_l \right) = \sum_{l=1}^{L} n_{l-1} n_l + \sum_{l=1}^{L} n_l$$

---

## 2. Complexity of Forward Propagation

In the forward pass, a mini-batch $X \in \mathbb{R}^{B \times n_0}$ propagates sequentially through each layer $l \in \{1, 2, \dots, L\}$.

### 2.1 Layer-by-Layer Arithmetic Operations (FLOPs)
For an arbitrary hidden layer $l \in \{1, \dots, L-1\}$:
1. **Affine Transformation:**
   $$Z^{[l]} = A^{[l-1]} W^{[l]} + \mathbf{1}_B b^{[l]}$$
   - Matrix Multiplication: $A^{[l-1]} \in \mathbb{R}^{B \times n_{l-1}}$ and $W^{[l]} \in \mathbb{R}^{n_{l-1} \times n_l}$.
     - Standard matrix multiplication computes $B \cdot n_l$ output scalar elements.
     - Each element requires an inner dot-product of dimension $n_{l-1}$, corresponding to $n_{l-1}$ multiplications and $n_{l-1} - 1$ additions.
     - Floating Point Operations (FLOPs): $\approx 2 B \cdot n_{l-1} \cdot n_l$.
     - Asymptotic Time Complexity: $\mathcal{O}(B \cdot n_{l-1} \cdot n_l)$.
   - Bias Addition (Broadcasting): Adding $b^{[l]} \in \mathbb{R}^{1 \times n_l}$ to each of the $B$ rows requires $B \cdot n_l$ additions:
     - Asymptotic Time Complexity: $\mathcal{O}(B \cdot n_l)$.

2. **Non-Linear Activation Function:**
   $$A^{[l]} = \sigma(Z^{[l]})$$
   - Applying element-wise activation (e.g., $\text{ReLU}(z) = \max(0, z)$ or $\text{Sigmoid}(z) = \frac{1}{1 + e^{-z}}$) over matrix $Z^{[l]} \in \mathbb{R}^{B \times n_l}$.
   - Number of scalar operations: $B \cdot n_l$.
   - Asymptotic Time Complexity: $\mathcal{O}(B \cdot n_l)$.

3. **Output Layer ($l = L$) & Softmax Normalization:**
   $$Z^{[L]} = A^{[L-1]} W^{[L]} + \mathbf{1}_B b^{[L]}, \quad A^{[L]} = \text{Softmax}(Z^{[L]})$$
   - Affine transformation: $\mathcal{O}(B \cdot n_{L-1} \cdot n_L + B \cdot n_L)$.
   - Numerically stable Softmax:
     $$A_{ik}^{[L]} = \frac{\exp(Z_{ik}^{[L]} - \max_j Z_{ij}^{[L]})}{\sum_{m=1}^K \exp(Z_{im}^{[L]} - \max_j Z_{ij}^{[L]})}$$
     - Row-wise maximum: $B \cdot K$ comparisons $\Rightarrow \mathcal{O}(B \cdot n_L)$.
     - Shifted exponentials and row-wise summations: $2 B \cdot K$ operations $\Rightarrow \mathcal{O}(B \cdot n_L)$.
     - Element-wise normalization division: $B \cdot K$ divisions $\Rightarrow \mathcal{O}(B \cdot n_L)$.
   - Overall Softmax complexity: $\mathcal{O}(B \cdot n_L)$.

4. **Batch Categorical Cross-Entropy Loss:**
   $$\mathcal{L} = -\frac{1}{B} \sum_{i=1}^B \sum_{k=1}^K Y_{ik} \log(A_{ik}^{[L]} + \epsilon)$$
   - Logarithm, element-wise multiplication with target matrix $Y \in \mathbb{R}^{B \times n_L}$, and summation:
   - Floating point operations: $3 B \cdot n_L \Rightarrow \mathcal{O}(B \cdot n_L)$.

### 2.2 Total Forward Pass Time Complexity
Summing across all $L$ layers:
$$T_{\text{forward}}(B) = \sum_{l=1}^{L} \mathcal{O}\left( B \cdot n_{l-1} \cdot n_l + B \cdot n_l \right) = \mathcal{O}\left( B \sum_{l=1}^{L} (n_{l-1} n_l + n_l) \right)$$

Recalling the definition of total trainable parameters $P = \sum_{l=1}^{L} (n_{l-1} n_l + n_l)$, we obtain:
$$\boxed{T_{\text{forward}}(B) = \mathcal{O}(B \cdot P)}$$

- **Per Epoch Complexity:** An epoch consists of $\lceil N / B \rceil$ mini-batches. The total forward pass time per epoch is:
  $$T_{\text{forward, epoch}} = \left( \frac{N}{B} \right) \cdot \mathcal{O}(B \cdot P) = \mathcal{O}(N \cdot P)$$
- **Full Training Run ($E$ Epochs):**
  $$T_{\text{forward, total}} = \mathcal{O}(E \cdot N \cdot P)$$

### 2.3 Forward Pass Space Complexity
- **Model Parameters (Persistent):** Storing weights $W^{[l]}$ and biases $b^{[l]}$ for $l \in \{1, \dots, L\}$ requires:
  $$\mathcal{S}_{\text{params}} = \sum_{l=1}^{L} (n_{l-1} n_l + n_l) = \mathcal{O}(P)$$
- **Forward Activations Cache (Dynamic per batch):** In order to execute backpropagation via the chain rule, the pre-activations $Z^{[l]}$ and post-activations $A^{[l]}$ must be retained in memory:
  $$\mathcal{S}_{\text{cache}} = \sum_{l=0}^{L} \text{size}(A^{[l]}) + \sum_{l=1}^{L} \text{size}(Z^{[l]}) = B \cdot n_0 + 2 B \sum_{l=1}^{L} n_l = \mathcal{O}\left( B \sum_{l=0}^{L} n_l \right)$$
- **Peak Forward Space:** $\mathcal{O}\left( P + B \sum_{l=0}^{L} n_l \right)$.

---

## 3. Complexity of Backward Propagation (Backprop)

Backpropagation computes the exact partial derivatives $\nabla_{W^{[l]}} \mathcal{L}$ and $\nabla_{b^{[l]}} \mathcal{L}$ by propagating error sensitivities $\delta^{[l]} = \frac{\partial \mathcal{L}}{\partial Z^{[l]}}$ in reverse order, from $l = L$ down to $1$.

### 3.1 Layer-by-Layer Derivative Derivation & Operation Count

1. **Output Layer Error Gradient ($l = L$):**
   For Softmax output coupled with Categorical Cross-Entropy, the derivative of the loss with respect to pre-activation logits $Z^{[L]}$ simplifies analytically to:
   $$\delta^{[L]} = \frac{\partial \mathcal{L}}{\partial Z^{[L]}} = \frac{1}{B} (A^{[L]} - Y) \in \mathbb{R}^{B \times n_L}$$
   - Element-wise subtraction across $B \times n_L$ matrix elements:
   - Operations: $B \cdot n_L \Rightarrow \mathcal{O}(B \cdot n_L)$.

2. **Weight and Bias Gradients at Layer $l$:**
   Applying the multivariate chain rule:
   $$\frac{\partial \mathcal{L}}{\partial W^{[l]}} = (A^{[l-1]})^T \delta^{[l]} \in \mathbb{R}^{n_{l-1} \times n_l}$$
   - Matrix product: $(A^{[l-1]})^T \in \mathbb{R}^{n_{l-1} \times B}$ multiplied by $\delta^{[l]} \in \mathbb{R}^{B \times n_l}$.
   - Number of scalar multiplications/additions: $2 \cdot n_{l-1} \cdot B \cdot n_l$.
   - Time Complexity: $\mathcal{O}(B \cdot n_{l-1} \cdot n_l)$.
   
   $$\frac{\partial \mathcal{L}}{\partial b^{[l]}} = \sum_{i=1}^B \delta_{i,:}^{[l]} = \mathbf{1}_B^T \delta^{[l]} \in \mathbb{R}^{1 \times n_l}$$
   - Summing over the batch dimension $B$: $B \cdot n_l$ additions $\Rightarrow \mathcal{O}(B \cdot n_l)$.

3. **Upstream Error Propagation (Backpropagating $\delta$ to Layer $l-1$):**
   To continue the chain rule to the preceding layer:
   $$\frac{\partial \mathcal{L}}{\partial A^{[l-1]}} = \delta^{[l]} (W^{[l]})^T \in \mathbb{R}^{B \times n_{l-1}}$$
   - Matrix product: $\delta^{[l]} \in \mathbb{R}^{B \times n_l}$ multiplied by $(W^{[l]})^T \in \mathbb{R}^{n_l \times n_{l-1}}$.
   - Number of scalar operations: $2 B \cdot n_l \cdot n_{l-1}$.
   - Time Complexity: $\mathcal{O}(B \cdot n_{l-1} \cdot n_l)$.
   
   The pre-activation error sensitivity for layer $l-1$ is then obtained via the Hadamard (element-wise) product with the activation derivative:
   $$\delta^{[l-1]} = \left( \delta^{[l]} (W^{[l]})^T \right) \odot \sigma'(Z^{[l-1]}) \in \mathbb{R}^{B \times n_{l-1}}$$
   - Element-wise product: $B \cdot n_{l-1}$ multiplications $\Rightarrow \mathcal{O}(B \cdot n_{l-1})$.

### 3.2 Total Backward Pass Time Complexity
Summing over all layers $l \in \{L, L-1, \dots, 1\}$:
$$T_{\text{backward}}(B) = \sum_{l=1}^{L} \left[ \mathcal{O}(B \cdot n_{l-1} \cdot n_l) + \mathcal{O}(B \cdot n_l) + \mathcal{O}(B \cdot n_{l-1} \cdot n_l) + \mathcal{O}(B \cdot n_{l-1}) \right]$$
$$T_{\text{backward}}(B) = \mathcal{O}\left( B \sum_{l=1}^{L} (n_{l-1} n_l + n_l) \right) = \boxed{\mathcal{O}(B \cdot P)}$$

- **Asymptotic Equivalence:** The asymptotic order of backpropagation is identical to the forward pass: $\mathcal{O}(B \cdot P)$.
- **Constant Factor FLOP Breakdown:** While asymptotically identical, backward propagation requires roughly **twice the FLOPs** of forward propagation. For each layer $l$, the forward pass computes **one** large matrix multiplication ($A^{[l-1]} W^{[l]}$), whereas the backward pass computes **two** large matrix multiplications of identical dimension:
  1. Gradient computation: $(A^{[l-1]})^T \delta^{[l]} \quad (2 B \cdot n_{l-1} \cdot n_l \text{ FLOPs})$
  2. Upstream error delta: $\delta^{[l]} (W^{[l]})^T \quad (2 B \cdot n_{l-1} \cdot n_l \text{ FLOPs})$
  Thus, $T_{\text{backward}} \approx 2 \cdot T_{\text{forward}}$, yielding a combined training iteration cost of $\approx 3 \cdot T_{\text{forward}}$.

### 3.3 Backward Pass Space Complexity
- **Gradient Buffers:** Gradients $\nabla_{W^{[l]}} \mathcal{L}$ and $\nabla_{b^{[l]}} \mathcal{L}$ must be stored to pass to the optimizer:
  $$\mathcal{S}_{\text{grads}} = \sum_{l=1}^{L} (n_{l-1} n_l + n_l) = \mathcal{O}(P)$$
- **Error Delta Workspace:** Storing $\delta^{[l]}$ during traversal requires $\mathcal{O}(B \cdot \max_l n_l)$ space if overwritten in-place, or $\mathcal{O}(B \sum_l n_l)$ if retained.
- **Combined Peak Backpropagation Memory:** $\mathcal{O}\left( P + B \sum_{l=0}^{L} n_l \right)$.

---

## 4. Per-Parameter Optimizer Update Complexity

Once backpropagation computes the gradient dictionary $g_t = \nabla_\theta \mathcal{L}$ containing $P$ scalar elements, the optimizer executes parameter updates. We systematically evaluate the 5 benchmarked algorithms.

### 4.1 Standard Stochastic Gradient Descent (SGD)
- **Mathematical Update Rule:**
  $$\theta_{t+1} = \theta_t - \eta g_t$$
- **Operations:** For each parameter $j \in \{1, \dots, P\}$, a scalar multiplication $\eta \cdot g_{t,j}$ and a subtraction $\theta_{t,j} - (\eta g_{t,j})$.
  - Total floating point operations: $2P$.
  - **Time Complexity:** $\mathcal{O}(P)$ per mini-batch update step.
- **Auxiliary State Space:** Standard SGD requires no historical state buffers:
  - **Extra Space Complexity:** $\mathcal{O}(1)$.

### 4.2 SGD with Classical Momentum
- **Mathematical Update Rule:**
  $$v_{t+1} = \beta v_t + \eta g_t, \quad \theta_{t+1} = \theta_t - v_{t+1}$$
  *(or equivalently $v_{t+1} = \beta v_t + g_t, \quad \theta_{t+1} = \theta_t - \alpha v_{t+1}$)*
- **Operations:** For each parameter $j \in \{1, \dots, P\}$:
  1. Scale previous velocity: $\beta \cdot v_{t,j}$ (1 mult).
  2. Scale gradient: $\eta \cdot g_{t,j}$ (1 mult).
  3. Sum velocity: $\beta v_{t,j} + \eta g_{t,j}$ (1 add).
  4. Update parameter: $\theta_{t,j} - v_{t+1,j}$ (1 sub).
  - Total floating point operations: $4P$.
  - **Time Complexity:** $\mathcal{O}(P)$ per update step.
- **Auxiliary State Space:** Requires maintaining a persistent velocity tensor $v \in \mathbb{R}^P$:
  - **Extra State Memory:** $1 \cdot P$ floating-point scalars $\Rightarrow \mathcal{O}(P)$.

### 4.3 AdaGrad (Adaptive Gradient Algorithm)
- **Mathematical Update Rule:**
  $$G_{t+1} = G_t + g_t \odot g_t$$
  $$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{G_{t+1}} + \epsilon} \odot g_t$$
- **Operations:** For each parameter $j \in \{1, \dots, P\}$:
  1. Square gradient: $g_{t,j}^2$ (1 mult).
  2. Accumulate squared sum: $G_{t,j} + g_{t,j}^2$ (1 add).
  3. Square root: $\sqrt{G_{t+1,j}}$ (1 root operation).
  4. Smoothing addition: $\sqrt{G_{t+1,j}} + \epsilon$ (1 add).
  5. Learning rate division: $\frac{\eta}{\sqrt{G_{t+1,j}} + \epsilon}$ (1 div).
  6. Parameter subtraction: $\theta_{t,j} - (\text{step}_j \cdot g_{t,j})$ (1 mult, 1 sub).
  - Total floating point operations: $\approx 7P$.
  - **Time Complexity:** $\mathcal{O}(P)$ per update step.
- **Auxiliary State Space:** Requires maintaining the cumulative squared gradient vector $G \in \mathbb{R}^P$:
  - **Extra State Memory:** $1 \cdot P$ floating-point scalars $\Rightarrow \mathcal{O}(P)$.

### 4.4 RMSprop (Root Mean Squared Propagation)
- **Mathematical Update Rule:**
  $$v_{t+1} = \beta v_t + (1 - \beta) (g_t \odot g_t)$$
  $$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{v_{t+1}} + \epsilon} \odot g_t$$
- **Operations:** For each parameter $j \in \{1, \dots, P\}$:
  1. Square gradient: $g_{t,j}^2$ (1 mult).
  2. Exponential decay: $\beta v_{t,j} + (1 - \beta) g_{t,j}^2$ (2 mult, 1 sub, 1 add).
  3. Square root: $\sqrt{v_{t+1,j}}$ (1 root).
  4. Epsilon addition: $\sqrt{v_{t+1,j}} + \epsilon$ (1 add).
  5. Scaled update: $\frac{\eta}{\sqrt{v_{t+1,j}} + \epsilon} \cdot g_{t,j}$ (1 div, 1 mult).
  6. Parameter update: $\theta_{t,j} - \text{step}_j$ (1 sub).
  - Total floating point operations: $\approx 9P$.
  - **Time Complexity:** $\mathcal{O}(P)$ per update step.
- **Auxiliary State Space:** Requires maintaining the exponentially decaying moving average buffer $v \in \mathbb{R}^P$:
  - **Extra State Memory:** $1 \cdot P$ floating-point scalars $\Rightarrow \mathcal{O}(P)$.

### 4.5 Adam (Adaptive Moment Estimation)
- **Mathematical Update Rule:**
  $$m_{t+1} = \beta_1 m_t + (1 - \beta_1) g_t \quad \text{(1st raw moment: mean)}$$
  $$v_{t+1} = \beta_2 v_t + (1 - \beta_2) (g_t \odot g_t) \quad \text{(2nd raw moment: uncentered variance)}$$
  $$\hat{m}_{t+1} = \frac{m_{t+1}}{1 - \beta_1^{t+1}}, \quad \hat{v}_{t+1} = \frac{v_{t+1}}{1 - \beta_2^{t+1}} \quad \text{(Bias correction)}$$
  $$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_{t+1}} + \epsilon} \odot \hat{m}_{t+1}$$
- **Operations:**
  - Computing scalar power terms $\beta_1^t$ and $\beta_2^t$ takes $\mathcal{O}(1)$ time once per batch step.
  - For each parameter $j \in \{1, \dots, P\}$:
    1. First moment update: $\beta_1 m_{t,j} + (1 - \beta_1) g_{t,j}$ (2 mult, 1 sub, 1 add).
    2. Second moment update: $\beta_2 v_{t,j} + (1 - \beta_2) g_{t,j}^2$ (3 mult, 1 sub, 1 add).
    3. Bias corrections: $\hat{m}_{t+1,j} = m_{t+1,j} / (1 - \beta_1^t)$ and $\hat{v}_{t+1,j} = v_{t+1,j} / (1 - \beta_2^t)$ (2 div).
    4. Square root and stabilization: $\sqrt{\hat{v}_{t+1,j}} + \epsilon$ (1 root, 1 add).
    5. Adaptive step computation: $\frac{\eta}{\sqrt{\hat{v}_{t+1,j}} + \epsilon} \cdot \hat{m}_{t+1,j}$ (1 div, 1 mult).
    6. Subtraction from parameter: $\theta_{t,j} - \text{step}_j$ (1 sub).
  - Total floating point operations: $\approx 15P$ to $16P$.
  - **Time Complexity:** $\mathcal{O}(P)$ per update step (highest constant factor among first-order methods).
- **Auxiliary State Space:**
  - Requires maintaining **two separate state tensors** across all $P$ parameters:
    1. First moment vector $m \in \mathbb{R}^P$.
    2. Second moment vector $v \in \mathbb{R}^P$.
  - **Extra State Memory:** $2 \cdot P$ floating-point scalars $\Rightarrow 2 \cdot \mathcal{O}(P) = \mathcal{O}(P)$.

---

## 5. Summary Comparison & Hardware Architectural Trade-Offs

The following master comparative table synthesizes the theoretical properties of each optimizer:

| Optimizer | Time Complexity (per Step) | FLOPs per Parameter (Approx.) | Auxiliary State Memory | Total Persistent Memory (Weights + States) | Arithmetic Characteristics | Relative Wall-Clock Overhead |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **SGD** | $\mathcal{O}(P)$ | $\approx 2$ | $\mathbf{0}$ ($0 \times P$) | $1 \times P$ scalars | Fused Multiply-Subtract (FMA) | Baseline (1.0x) |
| **SGD + Momentum** | $\mathcal{O}(P)$ | $\approx 4$ | $\mathbf{1 \times P}$ ($v_t$) | $2 \times P$ scalars | Linear vector additions | $\approx 1.05\times - 1.15\times$ |
| **AdaGrad** | $\mathcal{O}(P)$ | $\approx 7$ | $\mathbf{1 \times P}$ ($G_t$) | $2 \times P$ scalars | Square root + element-wise division | $\approx 1.15\times - 1.30\times$ |
| **RMSprop** | $\mathcal{O}(P)$ | $\approx 9$ | $\mathbf{1 \times P}$ ($v_t$) | $2 \times P$ scalars | EMA + square root + division | $\approx 1.20\times - 1.35\times$ |
| **Adam** | $\mathcal{O}(P)$ | $\approx 15$ | $\mathbf{2 \times P}$ ($m_t, v_t$) | $3 \times P$ scalars | Dual EMA + bias correction + sqrt + div | $\approx 1.35\times - 1.60\times$ |

### 5.1 Why Asymptotic Big-O Disguises Practical Runtime Variations
In classical asymptotic algorithm analysis, all 5 optimizers possess identical $\mathcal{O}(P)$ time complexity and $\mathcal{O}(P)$ space complexity (since linear state scaling is upper-bounded by $\mathcal{O}(P)$). However, in empirical benchmarking (`training execution time per epoch`), substantial wall-clock differences emerge due to three hardware and architectural factors:

1. **Arithmetic Intensity & Operation Latency:**
   - Standard SGD requires only primitive additions and multiplications, operations that are single-cycle on modern superscalar CPUs and vectorized via SIMD (e.g., AVX2 / AVX-512).
   - In contrast, adaptive methods (AdaGrad, RMSprop, Adam) require transcendental and non-linear scalar instructions: square root (`_mm256_sqrt_ps`) and division (`_mm256_div_ps`). On modern x86 architectures, floating-point division has an instruction latency of 10–14 cycles (compared to 3–4 cycles for fused multiply-accumulate).
2. **Memory Bandwidth & Cache Footprint (The "Memory Wall"):**
   - For an iteration over $P$ parameters in float64 ($8$ bytes per parameter):
     - **SGD:** Reads $W, g$ ($16$ bytes), writes $W$ ($8$ bytes) $\Rightarrow 24P$ bytes transferred.
     - **Adam:** Reads $W, g, m, v$ ($32$ bytes), writes $W, m, v$ ($24$ bytes) $\Rightarrow 56P$ bytes transferred ($2.33\times$ higher memory traffic).
   - Because modern vector units are memory-bandwidth-bound during element-wise updates, reading and writing two extra state buffers ($m_t, v_t$) frequently evicts L1/L2 cache lines, increasing CPU cache misses.
3. **Peak Training Memory Footprint:**
   The total memory required at peak training step is given by:
   $$\text{Memory}_{\text{peak}} = \underbrace{\mathcal{O}(P)}_{\text{Parameters } W, b} + \underbrace{\mathcal{O}(P)}_{\text{Gradients } \nabla W, \nabla b} + \underbrace{k \cdot \mathcal{O}(P)}_{\text{Optimizer States}} + \underbrace{\mathcal{O}\left(B \sum_{l=0}^L n_l\right)}_{\text{Forward Activations Cache}}$$
   where $k = 0$ for SGD, $k = 1$ for SGDMomentum, AdaGrad, and RMSprop, and $k = 2$ for Adam.

### 5.2 Theoretical Scalability Conclusion
While Adam and RMSprop incur higher per-epoch computational and memory footprints, their superior convergence rates per epoch typically yield lower *total wall-clock time to reach target loss* $\epsilon$ on non-convex landscapes compared to un-accelerated SGD. The empirical benchmarking performed by Member 5 will provide the quantitative validation for this theoretical trade-off.
