import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "part1"))

from gradient_descent import gradient_descent
from stochastic_gradient_descent import stochastic_gradient_descent


def sample_data():
    x = np.linspace(-1, 1, 30)
    X = np.column_stack((x, np.ones_like(x)))
    y = 3 * x + 2
    return X, y


def test_gd_single_update():
    X = np.array([[1.0], [2.0]])
    y = np.array([2.0, 4.0])

    weights, history = gradient_descent(
        X, y, learning_rate=0.1, epochs=1
    )

    np.testing.assert_allclose(weights, [1.0])


def test_gd_convergence():
    X, y = sample_data()
    weights, history = gradient_descent(
        X, y, learning_rate=0.1, epochs=500
    )

    np.testing.assert_allclose(weights, [3, 2], atol=1e-5)
    assert history[-1, 1] < 1e-10


def test_gd_history_shape():
    X, y = sample_data()
    _, history = gradient_descent(X, y, epochs=20)

    assert history.shape == (20, 4)
    assert np.isfinite(history).all()


def test_gd_loss_decreases():
    X, y = sample_data()
    _, history = gradient_descent(
        X, y, learning_rate=0.1, epochs=100
    )

    assert np.all(np.diff(history[:, 1]) <= 1e-10)


def test_sgd_convergence():
    X, y = sample_data()
    weights, history = stochastic_gradient_descent(
        X, y, learning_rate=0.01, epochs=500
    )

    np.testing.assert_allclose(weights, [3, 2], atol=1e-5)
    assert history[-1, 1] < 1e-10


def test_sgd_reproducibility():
    X, y = sample_data()

    w1, h1 = stochastic_gradient_descent(
        X, y, epochs=30, seed=42
    )

    w2, h2 = stochastic_gradient_descent(
        X, y, epochs=30, seed=42
    )

    np.testing.assert_array_equal(w1, w2)
    np.testing.assert_array_equal(h1, h2)


def test_sgd_history_shape():
    X, y = sample_data()
    _, history = stochastic_gradient_descent(
        X, y, epochs=20
    )

    assert history.shape == (20, 4)
    assert np.isfinite(history).all()


def test_optimizers_reduce_loss():
    X, y = sample_data()
    initial_loss = np.mean(y ** 2)

    for optimizer in (
        gradient_descent,
        stochastic_gradient_descent,
    ):
        _, history = optimizer(X, y, epochs=100)
        assert history[-1, 1] < initial_loss
