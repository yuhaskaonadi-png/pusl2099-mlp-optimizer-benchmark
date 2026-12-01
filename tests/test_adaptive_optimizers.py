import numpy as np
import pytest

from src.mlp import MLP
from src.train import train
from src.optimizers.adaptive import AdaGrad, RMSprop, Adam


@pytest.mark.parametrize(
    "optimizer, expected",
    [
        (AdaGrad(lr=0.1), np.array([0.9, 2.1])),
        (RMSprop(lr=0.1, rho=0.0), np.array([0.9, 2.1])),
        (Adam(lr=0.1, beta1=0.0, beta2=0.0), np.array([0.9, 2.1])),
    ],
)
def test_first_update_matches_expected_direction(optimizer, expected):
    params = {"w": np.array([1.0, 2.0])}
    grads = {"w": np.array([0.5, -0.25])}
    optimizer.update(params, grads)
    # With these settings, each coordinate's normalized first-step update
    # has magnitude lr (within numerical tolerance).
    np.testing.assert_allclose(params["w"], expected, atol=1e-7)


def test_adagrad_accumulates_squared_gradients():
    params = {"w": np.array([1.0])}
    opt = AdaGrad(lr=0.1)
    opt.update(params, {"w": np.array([2.0])})
    first_accumulator = opt.G["w"].copy()
    opt.update(params, {"w": np.array([2.0])})
    np.testing.assert_allclose(first_accumulator, [4.0])
    np.testing.assert_allclose(opt.G["w"], [8.0])


def test_rmsprop_state_persists_between_updates():
    params = {"w": np.array([1.0])}
    opt = RMSprop(lr=0.1, rho=0.5)
    opt.update(params, {"w": np.array([2.0])})
    opt.update(params, {"w": np.array([2.0])})
    np.testing.assert_allclose(opt.s["w"], [3.0])


def test_adam_tracks_step_and_moments():
    params = {"w": np.array([1.0])}
    opt = Adam(lr=0.1)
    opt.update(params, {"w": np.array([2.0])})
    opt.update(params, {"w": np.array([2.0])})
    assert opt.t == 2
    assert "w" in opt.m and "w" in opt.v


@pytest.mark.parametrize("optimizer_cls", [AdaGrad, RMSprop, Adam])
def test_multiple_parameter_arrays(optimizer_cls):
    params = {"W1": np.ones((2, 3)), "b1": np.zeros((1, 3))}
    grads = {"W1": np.full((2, 3), 0.2), "b1": np.full((1, 3), -0.1)}
    optimizer_cls().update(params, grads)
    assert params["W1"].shape == (2, 3)
    assert params["b1"].shape == (1, 3)
    assert np.all(params["W1"] < 1.0)
    assert np.all(params["b1"] > 0.0)


@pytest.mark.parametrize("optimizer_cls", [AdaGrad, RMSprop, Adam])
def test_mismatched_gradient_shape_raises(optimizer_cls):
    params = {"w": np.ones((2,))}
    grads = {"w": np.ones((3,))}
    with pytest.raises(ValueError, match="Gradient shape"):
        optimizer_cls().update(params, grads)


def test_train_loop_runs_with_all_adaptive_optimizers():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(80, 4))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    data = (X[:60], y[:60], X[60:], y[60:])

    for optimizer_cls in (AdaGrad, RMSprop, Adam):
        model = MLP([4, 8, 2], seed=42)
        history = train(
            model, optimizer_cls(), data,
            epochs=2, batch_size=10, seed=42
        )
        assert len(history["train_loss"]) == 2
        assert len(history["val_loss"]) == 2
        assert len(history["val_accuracy"]) == 2
        assert len(history["epoch_time"]) == 2
        assert np.all(np.isfinite(history["train_loss"]))
