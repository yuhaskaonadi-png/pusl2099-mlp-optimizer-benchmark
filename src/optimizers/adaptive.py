"""
adaptive.py - Adaptive Learning Rate Optimizers
Owner: Member 4 (Optimizer Lead B)

Contains implementations of:
1. AdaGrad (Adaptive Gradient Algorithm)
2. RMSprop (Root Mean Squared Propagation)
3. Adam (Adaptive Moment Estimation)
"""

from typing import Dict
import numpy as np
from src.optimizers.base import Optimizer


class AdaGrad(Optimizer):
    """
    AdaGrad (Adaptive Gradient Algorithm).

    Adapts learning rates individually per parameter by dividing by the square
    root of the sum of historical squared gradients.

    Update formulas:
        G_{t+1} = G_t + g_t^2  (element-wise)
        theta_{t+1} = theta_t - (eta / (sqrt(G_{t+1}) + epsilon)) * g_t

    where:
        G_t     : accumulated squared gradients buffer (initialized to 0)
        eta     : base learning rate
        epsilon : numerical stability smoothing term (e.g., 1e-8)
        g_t     : current gradient

    Complexity:
        Time  : O(P) per update step across P parameters.
        Space : O(P) auxiliary state memory (1 accumulator buffer G_t).
    """

    def __init__(self, learning_rate: float = 0.01, epsilon: float = 1e-8) -> None:
        super().__init__(learning_rate=learning_rate)
        self.epsilon = epsilon
        # Accumulated squared gradient buffer: Dict[str, np.ndarray]
        self.accumulated_sq_grads: Dict[str, np.ndarray] = {}

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Perform AdaGrad parameter update.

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
        TODO [Member 4]:
        1. Initialize accumulated_sq_grads with zeros on first iteration (t == 0).
        2. G_t = G_t + grad ** 2
        3. param = param - (learning_rate / (sqrt(G_t) + epsilon)) * grad
        4. Increment self.t by 1.
        """
        raise NotImplementedError("TODO [Member 4]: Implement AdaGrad.update().")


class RMSprop(Optimizer):
    """
    RMSprop (Root Mean Squared Propagation).

    Addresses AdaGrad's rapid diminishing learning rate by replacing the cumulative
    sum with an exponentially decaying moving average of squared gradients.

    Update formulas:
        v_{t+1} = beta * v_t + (1 - beta) * g_t^2  (element-wise)
        theta_{t+1} = theta_t - (eta / (sqrt(v_{t+1}) + epsilon)) * g_t

    where:
        v_t     : exponentially decaying moving average of squared gradients
        beta    : decay factor (commonly 0.9)
        eta     : learning rate
        epsilon : smoothing term to prevent division by zero (e.g., 1e-8)

    Complexity:
        Time  : O(P) per update step across P parameters.
        Space : O(P) auxiliary state memory (1 moving average buffer v_t).
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta: float = 0.9,
        epsilon: float = 1e-8
    ) -> None:
        super().__init__(learning_rate=learning_rate)
        self.beta = beta
        self.epsilon = epsilon
        # Moving average of squared gradients: Dict[str, np.ndarray]
        self.moving_avg_sq: Dict[str, np.ndarray] = {}

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Perform RMSprop parameter update.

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
        TODO [Member 4]:
        1. Initialize moving_avg_sq with zeros on first iteration (t == 0).
        2. v_t = beta * v_t + (1 - beta) * (grad ** 2)
        3. param = param - (learning_rate / (sqrt(v_t) + epsilon)) * grad
        4. Increment self.t by 1.
        """
        raise NotImplementedError("TODO [Member 4]: Implement RMSprop.update().")


class Adam(Optimizer):
    """
    Adam (Adaptive Moment Estimation).

    Combines the principles of Momentum (first moment vector: mean of gradients)
    and RMSprop (second moment vector: uncentered variance of gradients), including
    finite-sample bias corrections for both moments.

    Update formulas:
        m_{t+1} = beta1 * m_t + (1 - beta1) * g_t          (1st moment vector)
        v_{t+1} = beta2 * v_t + (1 - beta2) * g_t^2        (2nd raw moment vector)
        m_hat   = m_{t+1} / (1 - beta1^{t+1})              (bias-corrected 1st moment)
        v_hat   = v_{t+1} / (1 - beta2^{t+1})              (bias-corrected 2nd moment)
        theta_{t+1} = theta_t - (eta / (sqrt(v_hat) + epsilon)) * m_hat

    where:
        m_t     : first moment vector (initialized to 0)
        v_t     : second moment vector (initialized to 0)
        beta1   : exponential decay rate for first moment (default 0.9)
        beta2   : exponential decay rate for second moment (default 0.999)
        eta     : learning rate (default 0.001)
        epsilon : smoothing term (default 1e-8)

    Complexity:
        Time  : O(P) per update step across P parameters (higher constant factor than SGD/RMSprop).
        Space : 2 * O(P) = O(P) auxiliary state memory (two buffers: m_t and v_t).
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8
    ) -> None:
        super().__init__(learning_rate=learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        # First and second moment buffers: Dict[str, np.ndarray]
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Perform Adam parameter update with bias correction.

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
        TODO [Member 4]:
        1. Initialize m and v buffers with zeros on first iteration (t == 0).
        2. Increment time step: self.t += 1
        3. For each parameter key:
            m_t = beta1 * m + (1 - beta1) * grad
            v_t = beta2 * v + (1 - beta2) * (grad ** 2)
            m_hat = m_t / (1.0 - beta1 ** self.t)
            v_hat = v_t / (1.0 - beta2 ** self.t)
            param = param - (learning_rate / (sqrt(v_hat) + epsilon)) * m_hat
        """
        raise NotImplementedError("TODO [Member 4]: Implement Adam.update().")
