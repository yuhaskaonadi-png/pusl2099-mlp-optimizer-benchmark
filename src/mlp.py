"""
mlp.py - Multilayer Perceptron (MLP) Neural Network from Scratch
Owner: Member 2 (MLP Lead)

Responsibilities:
1. Initialize fully connected weights and biases with seeded random distributions
   (e.g., He normal or Xavier/Glorot initialization).
2. Implement forward propagation across L layers with non-linear hidden activations
   (e.g., ReLU or Sigmoid) and a Softmax output layer.
3. Compute categorical cross-entropy loss and classification accuracy.
4. Implement backward propagation (analytic gradient calculation via chain rule)
   for all weight matrices and bias vectors.
5. Provide get_params() and set_params() for seamless interfacing with optimizers.
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np


class MLP:
    """
    Multilayer Perceptron classifier implemented purely with NumPy.

    Parameters
    ----------
    layer_sizes : List[int]
        List of layer neuron counts: [n_input, n_hidden1, ..., n_output].
        E.g., [16, 32, 16, 10] defines an input layer with 16 features,
        two hidden layers with 32 and 16 neurons, and 10 output route classes.
    activation : str, default='relu'
        Hidden layer activation function: 'relu' or 'sigmoid'.
    seed : int, default=42
        Random seed for deterministic parameter initialization.
    """

    def __init__(
        self,
        layer_sizes: List[int],
        activation: str = "relu",
        seed: int = 42
    ) -> None:
        self.layer_sizes = layer_sizes
        self.activation_name = activation.lower()
        self.seed = seed
        self.num_layers = len(layer_sizes) - 1

        # Parameter storage: Dict[str, np.ndarray] mapping 'W1', 'b1', 'W2', 'b2', ...
        self.params: Dict[str, np.ndarray] = {}

        # Cache storage for backpropagation: Z (pre-activations) and A (post-activations)
        self.cache: Dict[str, np.ndarray] = {}

        # Gradients storage: Dict[str, np.ndarray] mapping 'dW1', 'db1', 'dW2', 'db2', ...
        self.grads: Dict[str, np.ndarray] = {}

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """
        Initialize network weights and biases using a seeded random generator.

        Notes
        -----
        TODO [Member 2]:
        - For ReLU: use He / Kaiming initialization: W ~ N(0, 2 / n_{l-1}).
        - For Sigmoid: use Xavier / Glorot initialization: W ~ N(0, 2 / (n_{l-1} + n_l)).
        - Biases initialized to zeros: b ~ zeros((1, n_l)).
        """
        raise NotImplementedError("TODO [Member 2]: Implement weight and bias initialization.")

    def _activate(self, Z: np.ndarray) -> np.ndarray:
        """
        Compute non-linear hidden activation function.

        Parameters
        ----------
        Z : np.ndarray
            Linear pre-activation matrix of shape (B, n_l).

        Returns
        -------
        np.ndarray
            Activated values A of shape (B, n_l).
        """
        raise NotImplementedError("TODO [Member 2]: Implement activation function (ReLU or Sigmoid).")

    def _activate_derivative(self, Z: np.ndarray) -> np.ndarray:
        """
        Compute element-wise derivative of hidden activation function with respect to Z.

        Parameters
        ----------
        Z : np.ndarray
            Pre-activation matrix of shape (B, n_l).

        Returns
        -------
        np.ndarray
            Derivative values dsigma/dZ of shape (B, n_l).
        """
        raise NotImplementedError("TODO [Member 2]: Implement activation derivative.")

    def _softmax(self, Z: np.ndarray) -> np.ndarray:
        """
        Compute numerically stable Softmax probabilities for the output layer.

        Parameters
        ----------
        Z : np.ndarray
            Output logits of shape (B, n_output).

        Returns
        -------
        np.ndarray
            Probabilities matrix of shape (B, n_output) where each row sums to 1.
        """
        raise NotImplementedError("TODO [Member 2]: Implement numerically stable softmax.")

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Execute forward propagation through all layers.

        Parameters
        ----------
        X : np.ndarray
            Input batch of shape (B, n_input).

        Returns
        -------
        np.ndarray
            Output class probabilities of shape (B, n_output).

        Notes
        -----
        TODO [Member 2]:
        - For layer l in 1..L-1:
            Z^[l] = A^[l-1] W^[l] + b^[l]
            A^[l] = activation(Z^[l])
        - For output layer L:
            Z^[L] = A^[L-1] W^[L] + b^[L]
            A^[L] = softmax(Z^[L])
        - Cache all A and Z matrices for backward pass.
        """
        raise NotImplementedError("TODO [Member 2]: Implement forward pass.")

    def compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute average categorical cross-entropy loss over a mini-batch.

        Parameters
        ----------
        y_pred : np.ndarray
            Predicted probabilities of shape (B, n_output).
        y_true : np.ndarray
            Ground truth one-hot targets of shape (B, n_output) or class indices of shape (B,).

        Returns
        -------
        float
            Scalar cross-entropy loss.

        Notes
        -----
        TODO [Member 2]: Add small epsilon (e.g., 1e-15) inside log to prevent log(0) numerical instability.
        """
        raise NotImplementedError("TODO [Member 2]: Implement cross-entropy loss.")

    def backward(self, y_true: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Execute backpropagation to compute analytic gradients of the loss with respect
        to all trainable parameters.

        Parameters
        ----------
        y_true : np.ndarray
            Ground truth one-hot targets of shape (B, n_output) or class indices of shape (B,).

        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary of gradients matching parameter keys:
            {'dW1': ..., 'db1': ..., 'dW2': ..., 'db2': ..., ...}

        Notes
        -----
        TODO [Member 2]:
        - Output layer error: delta^[L] = A^[L] - Y
        - For l = L down to 1:
            dW^[l] = (1 / B) * (A^[l-1])^T @ delta^[l]
            db^[l] = (1 / B) * sum(delta^[l], axis=0, keepdims=True)
            delta^[l-1] = (delta^[l] @ (W^[l])^T) * activation_prime(Z^[l-1])
        - Store and return gradients in self.grads.
        """
        raise NotImplementedError("TODO [Member 2]: Implement backpropagation.")

    def get_params(self) -> Dict[str, np.ndarray]:
        """
        Return a copy or reference to the current trainable parameter dictionary.

        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary containing 'W1', 'b1', 'W2', 'b2', ...
        """
        return self.params

    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """
        Update model parameters from an external parameter dictionary.

        Parameters
        ----------
        params : Dict[str, np.ndarray]
            Dictionary containing 'W1', 'b1', 'W2', 'b2', ...
        """
        self.params = params

    def clone_params(self) -> Dict[str, np.ndarray]:
        """
        Deep copy model weights to ensure identical initializations across optimizers.

        Returns
        -------
        Dict[str, np.ndarray]
            Deep copy of self.params.
        """
        return {k: v.copy() for k, v in self.params.items()}
