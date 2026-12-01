
import numpy as np

from src.mlp import MLP
from src.optimizers import AdaGrad, RMSprop, Adam, SGD, SGDMomentum
from src.train import train


def test_adagrad_hand_check():
    params = {"w": np.array([1.0])}
    grads = {"w": np.array([2.0])}
    opt = AdaGrad(lr=0.1, eps=0.0)
    opt.update(params, grads)  # G=4; step=0.1*2/sqrt(4)=0.1
    assert np.isclose(params["w"][0], 0.9)
    opt.update(params, grads)  # G=8
    assert np.isclose(params["w"][0], 0.9 - 0.2 / np.sqrt(8))


def test_rmsprop_hand_check():
    params = {"w": np.array([1.0])}
    grads = {"w": np.array([2.0])}
    opt = RMSprop(lr=0.1, rho=0.9, eps=0.0)
    opt.update(params, grads)  # s=0.4
    assert np.isclose(params["w"][0], 1.0 - 0.2 / np.sqrt(0.4))


def test_adam_hand_check():
    params = {"w": np.array([1.0])}
    grads = {"w": np.array([2.0])}
    opt = Adam(lr=0.1, eps=0.0)
    opt.update(params, grads)  # bias-corrected m_hat=2, v_hat=4
    assert np.isclose(params["w"][0], 0.9)
    assert opt.t == 1


def test_adam_t_counts_calls_not_params():
    params = {"a": np.zeros(2), "b": np.zeros(3)}
    grads = {"a": np.ones(2), "b": np.ones(3)}
    opt = Adam()
    opt.update(params, grads)
    opt.update(params, grads)
    assert opt.t == 2


def test_loss_decreases_on_tiny_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0).astype(int)
    data = (X[:150], y[:150], X[150:], y[150:])

    base = MLP([6, 16, 3], seed=42)
    initial_params = base.clone_params()
    optimizers = [
        ("AdaGrad", AdaGrad(lr=0.05)),
        ("RMSprop", RMSprop(lr=0.005)),
        ("Adam", Adam(lr=0.005)),
    ]
    for name, optimizer in optimizers:
        model = MLP([6, 16, 3], seed=42)
        model.set_params(initial_params)
        history = train(model, optimizer, data, epochs=25, batch_size=16, seed=1)
        assert history["train_loss"][-1] < history["train_loss"][0], name


if __name__ == "__main__":
    tests = [value for name, value in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
