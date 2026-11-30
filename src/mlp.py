import copy
import numpy as np


class MLP:
    """
    Multilayer Perceptron (MLP) Classifier implemented from scratch using NumPy.
    Designed for the PUSL2099 Intelligent Routing & Decision System.
    """

    def __init__(self, layer_dims, activation="relu", seed=42):
        """
        Initialize the MLP architecture and parameters.

        Args:
            layer_dims (list[int]): Neurons per layer, e.g. [input_dim, 64, 32, num_classes].
            activation (str): Hidden layer activation function ('relu' or 'sigmoid').
            seed (int): Random seed for reproducible weight initialization.
        """
        if len(layer_dims) < 2:
            raise ValueError(
                "layer_dims must contain at least input and output dimensions."
            )
        if activation not in ("relu", "sigmoid"):
            raise ValueError("activation must be either 'relu' or 'sigmoid'.")

        self.layer_dims = layer_dims
        self.num_layers = len(layer_dims) - 1
        self.activation_name = activation
        self.seed = seed

        # Parameters and gradients stored as dictionaries for optimizer integration
        self.params = {}
        self.grads = {}
        self.cache = {}

        self._init_weights(seed)

    def _init_weights(self, seed):
        """
        Initialize weights using He (Kaiming) for ReLU and Glorot (Xavier) for Sigmoid.
        Biases are initialized to zeros.
        """
        rng = np.random.default_rng(seed)

        for l in range(1, self.num_layers + 1):
            n_in = self.layer_dims[l - 1]
            n_out = self.layer_dims[l]

            if l < self.num_layers:
                if self.activation_name == "relu":
                    # He initialization: Var(W) = 2 / n_in
                    scale = np.sqrt(2.0 / n_in)
                else:
                    # Glorot/Xavier initialization: Var(W) = 2 / (n_in + n_out)
                    scale = np.sqrt(2.0 / (n_in + n_out))
            else:
                # Output layer (Softmax) uses Xavier initialization
                scale = np.sqrt(2.0 / (n_in + n_out))

            self.params[f"W{l}"] = rng.normal(0.0, scale, size=(n_in, n_out))
            self.params[f"b{l}"] = np.zeros((1, n_out), dtype=np.float64)

    # ------------------------------------------------------------------
    # Activation Functions & Derivatives
    # ------------------------------------------------------------------
    @staticmethod
    def _relu(z):
        return np.maximum(0.0, z)

    @staticmethod
    def _relu_derivative(z):
        return (z > 0.0).astype(np.float64)

    @staticmethod
    def _sigmoid(z):
        # Clip to prevent overflow in exp(-z)
        z_clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def _sigmoid_derivative(self, z):
        s = self._sigmoid(z)
        return s * (1.0 - s)

    @staticmethod
    def _softmax(z):
        # Numerically stable Softmax: subtract row-wise max
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _activate(self, z):
        if self.activation_name == "relu":
            return self._relu(z)
        return self._sigmoid(z)

    def _activate_derivative(self, z):
        if self.activation_name == "relu":
            return self._relu_derivative(z)
        return self._sigmoid_derivative(z)

    # ------------------------------------------------------------------
    # Label Helper (Handles both One-Hot and Integer Labels)
    # ------------------------------------------------------------------
    def _to_one_hot(self, y):
        y = np.asarray(y)
        if y.ndim == 2:
            return y.astype(np.float64)
        num_classes = self.layer_dims[-1]
        one_hot = np.zeros((y.shape[0], num_classes), dtype=np.float64)
        one_hot[np.arange(y.shape[0]), y.astype(int)] = 1.0
        return one_hot

    # ------------------------------------------------------------------
    # Forward Propagation, Loss & Backpropagation
    # ------------------------------------------------------------------
    def forward(self, X):
        """
        Perform forward propagation through all layers.

        Args:
            X (np.ndarray): Input batch of shape (B, n_0).

        Returns:
            np.ndarray: Output class probabilities of shape (B, K).
        """
        A = np.asarray(X, dtype=np.float64)
        self.cache = {"A0": A}

        # Hidden layers
        for l in range(1, self.num_layers):
            W = self.params[f"W{l}"]
            b = self.params[f"b{l}"]
            Z = A @ W + b
            A = self._activate(Z)
            self.cache[f"Z{l}"] = Z
            self.cache[f"A{l}"] = A

        # Output layer (Softmax)
        L = self.num_layers
        Z_L = A @ self.params[f"W{L}"] + self.params[f"b{L}"]
        A_L = self._softmax(Z_L)
        self.cache[f"Z{L}"] = Z_L
        self.cache[f"A{L}"] = A_L

        return A_L

    def loss(self, y_pred, y_true, eps=1e-15):
        """
        Categorical Cross-Entropy loss (mean over the batch).

        L = -(1/B) * sum_i sum_k  Y_ik * log(p_ik)

        Args:
            y_pred (np.ndarray): Predicted probabilities of shape (B, K).
            y_true (np.ndarray): True labels, one-hot (B, K) or integer indices (B,).
            eps (float): Clipping constant to avoid log(0).

        Returns:
            float: Scalar mean cross-entropy loss.
        """
        Y = self._to_one_hot(y_true)
        B = Y.shape[0]
        y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
        return float(-np.sum(Y * np.log(y_pred_clipped)) / B)

    # Backward-compatible alias (older code may call compute_loss)
    compute_loss = loss

    def backward(self, y_true):
        """
        Perform analytic backpropagation to compute gradients for all parameters.
        Must be called after forward(X).

        Args:
            y_true (np.ndarray): True labels, one-hot (B, K) or integer indices (B,).

        Returns:
            dict[str, np.ndarray]: Gradients matching keys in self.params.
        """
        Y = self._to_one_hot(y_true)
        B = Y.shape[0]
        L = self.num_layers
        self.grads = {}

        # Output layer error delta: dL/dZ^[L] = A^[L] - Y  (Softmax + cross-entropy)
        delta = self.cache[f"A{L}"] - Y

        for l in range(L, 0, -1):
            A_prev = self.cache[f"A{l - 1}"]

            # Parameter gradients averaged over mini-batch B
            self.grads[f"W{l}"] = (A_prev.T @ delta) / B
            self.grads[f"b{l}"] = np.sum(delta, axis=0, keepdims=True) / B

            # Propagate error upstream to layer l - 1
            if l > 1:
                W_curr = self.params[f"W{l}"]
                Z_prev = self.cache[f"Z{l - 1}"]
                delta = (delta @ W_curr.T) * self._activate_derivative(Z_prev)

        return self.grads

    # ------------------------------------------------------------------
    # Inference & Evaluation Utilities
    # ------------------------------------------------------------------
    def predict(self, X):
        """Return predicted class indices of shape (B,)."""
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def accuracy(self, X, y_true):
        """Return classification accuracy as a percentage (0.0 to 100.0)."""
        preds = self.predict(X)
        y_arr = np.asarray(y_true)
        true_indices = np.argmax(y_arr, axis=1) if y_arr.ndim == 2 else y_arr
        return float(np.mean(preds == true_indices) * 100.0)

    # ------------------------------------------------------------------
    # Fairness Protocol Utilities (for the Experiments module)
    # ------------------------------------------------------------------
    def clone_params(self):
        """Return a deep copy of current parameters for identical-init benchmarking."""
        return copy.deepcopy(self.params)

    def set_params(self, new_params):
        """Load a saved parameter dictionary (deep-copied to prevent aliasing)."""
        self.params = copy.deepcopy(new_params)

    # ------------------------------------------------------------------
    # Numerical Gradient Checking (Verification for Section A.2)
    # ------------------------------------------------------------------
    def gradient_check(self, X, y_true, h=1e-5):
        """
        Verify analytic backpropagation gradients against central finite differences.

        Returns:
            float: Maximum relative error across all parameters (< 1e-6 indicates pass).
        """
        self.forward(X)
        analytic_grads = copy.deepcopy(self.backward(y_true))
        max_rel_error = 0.0

        for key, param in self.params.items():
            num_grad = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])

            while not it.finished:
                idx = it.multi_index
                orig_val = param[idx]

                param[idx] = orig_val + h
                loss_plus = self.loss(self.forward(X), y_true)

                param[idx] = orig_val - h
                loss_minus = self.loss(self.forward(X), y_true)

                param[idx] = orig_val
                num_grad[idx] = (loss_plus - loss_minus) / (2.0 * h)
                it.iternext()

            # Relative error
            diff = np.linalg.norm(analytic_grads[key] - num_grad)
            denom = (
                np.linalg.norm(analytic_grads[key]) + np.linalg.norm(num_grad) + 1e-12
            )
            max_rel_error = max(max_rel_error, diff / denom)

        return float(max_rel_error)


if __name__ == "__main__":
    # Quick self-test & gradient check verification
    np.random.seed(42)
    X_dummy = np.random.randn(16, 10)
    y_dummy = np.random.randint(0, 4, size=(16,))

    for act in ("relu", "sigmoid"):
        model = MLP(layer_dims=[10, 16, 8, 4], activation=act, seed=42)
        err = model.gradient_check(X_dummy, y_dummy)
        print(
            f"[{act.upper()}] Max Relative Gradient Error: {err:.2e} -> "
            f"{'PASS' if err < 1e-6 else 'FAIL'}"
        )