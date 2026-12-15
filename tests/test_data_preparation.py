import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "part2"))

from data_preparation import prepare_data


def test_dataset_dimensions():
    X_train, X_val, X_test, *_ = prepare_data()

    assert X_train.shape == (398, 30)
    assert X_val.shape == (85, 30)
    assert X_test.shape == (86, 30)


def test_total_samples():
    X_train, X_val, X_test, *_ = prepare_data()

    assert len(X_train) + len(X_val) + len(X_test) == 569


def test_binary_labels():
    _, _, _, y_train, y_val, y_test, _ = prepare_data()

    labels = np.concatenate([y_train, y_val, y_test])

    assert set(labels) == {0, 1}
    assert np.bincount(labels).tolist() == [357, 212]


def test_no_missing_or_infinite_values():
    X_train, X_val, X_test, *_ = prepare_data()

    for X in (X_train, X_val, X_test):
        assert np.isfinite(X).all()


def test_training_standardization():
    X_train, *_ = prepare_data()

    np.testing.assert_allclose(
        X_train.mean(axis=0), 0, atol=1e-10
    )

    np.testing.assert_allclose(
        X_train.std(axis=0), 1, atol=1e-10
    )


def test_scaler_fitted_on_training_only():
    *_, scaler = prepare_data()

    dataset = load_breast_cancer()

    X_train, _, _, _ = train_test_split(
        dataset.data,
        1 - dataset.target,
        test_size=0.30,
        random_state=42,
        stratify=1 - dataset.target,
    )

    np.testing.assert_allclose(
        scaler.mean_, X_train.mean(axis=0)
    )

    np.testing.assert_allclose(
        scaler.var_, X_train.var(axis=0)
    )

    assert scaler.n_samples_seen_ == 398


def test_reproducible_split():
    first = prepare_data()
    second = prepare_data()

    for a, b in zip(first[:6], second[:6]):
        np.testing.assert_array_equal(a, b)


def test_stratified_class_distribution():
    _, _, _, y_train, y_val, y_test, _ = prepare_data()

    overall_ratio = 212 / 569

    for y in (y_train, y_val, y_test):
        assert abs(y.mean() - overall_ratio) < 0.02


def test_splits_do_not_overlap():
    X_train, X_val, X_test, *_ = prepare_data()

    train = set(map(tuple, X_train))
    val = set(map(tuple, X_val))
    test = set(map(tuple, X_test))

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
