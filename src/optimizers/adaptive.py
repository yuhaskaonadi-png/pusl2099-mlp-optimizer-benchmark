
import numpy as np
from .base import Optimizer


def _validate(params, grads):
    if not isinstance(params, dict) or not isinstance(grads, dict):
        raise TypeError("params and grads must be dictionaries.")
    if params.keys() != grads.keys():
        missing = params.keys() - grads.keys()
        extra = grads.keys() - params.keys()
        raise KeyError(f"Parameter/gradient keys differ; missing gradients={sorted(missing)}, extra gradients={sorted(extra)}.")
    for key, param in params.items():
        if not isinstance(param, np.ndarray):
            raise TypeError(f"Parameter {key!r} must be a NumPy array.")
        grad = np.asarray(grads[key])
        if grad.shape != param.shape:
            raise ValueError(f"Gradient shape for {key!r} is {grad.shape}; expected {param.shape}.")
        if not np.all(np.isfinite(grad)):
            raise ValueError(f"Gradient for {key!r} contains non-finite values.")


class AdaGrad(Optimizer):
    def __init__(self, lr=0.01, eps=1e-8):
        super().__init__(lr)
        if lr <= 0 or eps < 0:
            raise ValueError("lr must be positive and eps must be non-negative.")
        self.eps = eps
        self.G = {}

    def update(self, params, grads):
        _validate(params, grads)
        for key, param in params.items():
            grad = np.asarray(grads[key], dtype=param.dtype)
            if key not in self.G:
                self.G[key] = np.zeros_like(param)
            self.G[key] += grad * grad
            param -= self.lr * grad / (np.sqrt(self.G[key]) + self.eps)


class RMSprop(Optimizer):
    def __init__(self, lr=0.001, rho=0.9, eps=1e-8):
        super().__init__(lr)
        if lr <= 0 or eps < 0:
            raise ValueError("lr must be positive and eps must be non-negative.")
        if not 0 <= rho < 1:
            raise ValueError("rho must satisfy 0 <= rho < 1.")
        self.rho = rho
        self.eps = eps
        self.s = {}

    def update(self, params, grads):
        _validate(params, grads)
        for key, param in params.items():
            grad = np.asarray(grads[key], dtype=param.dtype)
            if key not in self.s:
                self.s[key] = np.zeros_like(param)
            self.s[key] = self.rho * self.s[key] + (1.0 - self.rho) * (grad * grad)
            param -= self.lr * grad / (np.sqrt(self.s[key]) + self.eps)


class Adam(Optimizer):
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(lr)
        if lr <= 0 or eps < 0:
            raise ValueError("lr must be positive and eps must be non-negative.")
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("beta1 and beta2 must satisfy 0 <= beta < 1.")
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0

    def update(self, params, grads):
        _validate(params, grads)
        self.t += 1
        for key, param in params.items():
            grad = np.asarray(grads[key], dtype=param.dtype)
            if key not in self.m:
                self.m[key] = np.zeros_like(param)
                self.v[key] = np.zeros_like(param)
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[key] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1.0 - self.beta2 ** self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
