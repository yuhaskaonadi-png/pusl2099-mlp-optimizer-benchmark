"""
base.py - Base Optimizer Interface
Owner: Member 3 (Optimizer Lead A)

This module defines the abstract base class `Optimizer` that establishes
the standard contract for all parameter update algorithms.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import numpy as np


class Optimizer(ABC):
    """
    Abstract base class for all optimization algorithms.

    Every optimizer maintains internal state buffers (e.g., velocity, accumulated
    squared gradients, moving averages) and updates model parameters in-place or returns
    updated parameter dictionaries based on computed backpropagation gradients.

    Parameters
    ----------
    learning_rate : float
        Step size hyperparameter (eta / alpha).
    """

    def __init__(self, learning_rate: float = 0.01) -> None:
        self.learning_rate = learning_rate
        self.state: Dict[str, Any] = {}
        self.t: int = 0  # Time step / iteration counter

    @abstractmethod
    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Update model parameters using computed gradients.

        Parameters
        ----------
        params : Dict[str, np.ndarray]
            Current model parameters dictionary, e.g., {'W1': ..., 'b1': ..., ...}.
        grads : Dict[str, np.ndarray]
            Gradients of the loss with respect to parameters, e.g., {'dW1': ..., 'db1': ..., ...}.

        Returns
        -------
        Dict[str, np.ndarray]
            Updated parameter dictionary.

        Notes
        -----
        Must be implemented by concrete subclasses (SGD, SGDMomentum, AdaGrad, RMSprop, Adam).
        """
        raise NotImplementedError("Subclasses must implement update(params, grads).")

    def reset(self) -> None:
        """
        Reset internal optimizer state buffers (e.g., velocities, moment estimates)
        and iteration counter back to initial conditions.
        """
        self.state.clear()
        self.t = 0
