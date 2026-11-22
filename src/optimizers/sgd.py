"""
sgd.py - First-Order Gradient Descent Algorithms
Owner: Member 3 (Optimizer Lead A)

Contains implementations of:
1. Standard Stochastic Gradient Descent (SGD)
2. SGD with Classical Momentum
"""

from typing import Dict
import numpy as np
from src.optimizers.base import Optimizer


class SGD(Optimizer):
    """
    Standard Stochastic Gradient Descent (SGD).

    Parameter update formula:
        theta_{t+1} = theta_t - eta * g_t

    where:
        theta_t : parameter vector at time step t
        eta     : learning rate
        g_t     : gradient of the loss at time step t

    Complexity:
        Time  : O(P) per update step across P parameters.
        Space : O(1) auxiliary state memory (stateless).
    """

    def __init__(self, learning_rate: float = 0.01) -> None:
        super().__init__(learning_rate=learning_rate)

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Perform standard SGD parameter update.

        Parameters
        ----------
        params : Dict[str, np.ndarray]
            Current model parameters {'W1': ..., 'b1': ..., ...}.
        grads : Dict[str, np.ndarray]
            Loss gradients {'dW1': ..., 'db1': ..., ...}.

        Returns
        -------
        Dict[str, np.ndarray]
            Updated parameter dictionary.

        Notes
        -----
        TODO [Member 3]: Implement the in-place or returned parameter subtraction:
        param = param - self.learning_rate * grad.
        Increment self.t by 1.
        """
        raise NotImplementedError("TODO [Member 3]: Implement SGD.update().")


class SGDMomentum(Optimizer):
    """
    Stochastic Gradient Descent with Classical Momentum.

    Maintains a velocity buffer v_t to accelerate descent in consistent directions
    and dampen oscillations in high-curvature dimensions.

    Update formulas:
        v_{t+1} = beta * v_t + eta * g_t
        theta_{t+1} = theta_t - v_{t+1}

    (Alternative formulation: v_{t+1} = beta * v_t + (1 - beta) * g_t or Polyak formulation).

    where:
        v_t  : velocity buffer (initialized to zeros)
        beta : momentum decay factor (typically 0.9)
        eta  : learning rate
        g_t  : current gradient

    Complexity:
        Time  : O(P) per update step across P parameters.
        Space : O(P) auxiliary state memory (1 velocity buffer per parameter).
    """

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.9) -> None:
        super().__init__(learning_rate=learning_rate)
        self.momentum = momentum
        # Velocity buffers dictionary: {'W1': np.ndarray, 'b1': np.ndarray, ...}
        self.velocities: Dict[str, np.ndarray] = {}

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Perform SGD with Momentum parameter update.

        Parameters
        ----------
        params : Dict[str, np.ndarray]
            Current model parameters {'W1': ..., 'b1': ..., ...}.
        grads : Dict[str, np.ndarray]
            Loss gradients {'dW1': ..., 'db1': ..., ...}.

        Returns
        -------
        Dict[str, np.ndarray]
            Updated parameter dictionary.

        Notes
        -----
        TODO [Member 3]:
        1. Initialize velocity buffer to zeros on first call (t == 0).
        2. For each key:
            v_t = self.momentum * self.velocities[key] + self.learning_rate * grads[grad_key]
            params[key] = params[key] - v_t
            self.velocities[key] = v_t
        3. Increment self.t by 1.
        """
        raise NotImplementedError("TODO [Member 3]: Implement SGDMomentum.update().")
