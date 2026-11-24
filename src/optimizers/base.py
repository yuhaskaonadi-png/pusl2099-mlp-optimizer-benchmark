class Optimizer:
    """Base class. update() modifies params in place using grads."""

    def __init__(self, lr=0.01):
        self.lr = lr

    def update(self, params: dict, grads: dict) -> None:
        raise NotImplementedError