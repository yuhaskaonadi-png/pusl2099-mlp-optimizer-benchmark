import numpy as np
from .base import Optimizer


class SGD(Optimizer):
    """theta <- theta - lr * g"""

    def update(self, params, grads):
        for k in params:
            params[k] -= self.lr * grads[k]


class SGDMomentum(Optimizer):
    """v <- beta*v + g ;  theta <- theta - lr * v"""

    def __init__(self, lr=0.01, momentum=0.9):
        super().__init__(lr)
        self.momentum = momentum
        self.v = {}

    def update(self, params, grads):
        for k in params:
            if k not in self.v:
                self.v[k] = np.zeros_like(params[k])
            self.v[k] = self.momentum * self.v[k] + grads[k]
            params[k] -= self.lr * self.v[k]