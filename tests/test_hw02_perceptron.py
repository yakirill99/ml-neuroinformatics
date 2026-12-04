"""Тесты собственной реализации перцептрона и активации step.

Каждый тест фиксирует поведение, о котором договорились в карточке hw02
(вариант A — «увидеть обучение изнутри»): правило Розеблатта, обновление
порога w0, политика при z = 0, сходимость и трассировка.
"""

import numpy as np
import pytest

from nnlib.models.perceptron import Perceptron, step

# ---------------------------------------------------------------- активация


def test_step_basic_values() -> None:
    assert step(2.0) == 1
    assert step(-0.5) == 0
    np.testing.assert_array_equal(step(np.array([2.0, -0.5, 0.0])), [1, 0, 1])


def test_step_zero_policy() -> None:
    """z = 0 — граничный случай: политика задаётся явно (нюанс №3 карточки)."""
    assert step(0.0, threshold_at_zero=1) == 1
    assert step(0.0, threshold_at_zero=0) == 0


def test_step_bad_policy_raises() -> None:
    with pytest.raises(ValueError, match="threshold_at_zero"):
        step(0.0, threshold_at_zero=2)


# ------------------------------------------------- правило Розеблатта (руками)


def test_single_update_matches_hand_computation() -> None:
    """Один ошибочный прогноз: w := w + eta*(t-y)*[1, x] — включая порог w0.

    Ручной расчёт: X=(1,0,1), t=1, w=(0.2, -0.3, 0.4, -0.1), eta=0.5.
    z = 0.2 - 0.3 + 0 - 0.1 = -0.2 -> y=0 != t=1 -> коррекция на
    0.5 * 1 * (1, 1, 0, 1) = (0.5, 0.5, 0, 0.5).
    """
    model = Perceptron(eta=0.5, w_init=np.array([0.2, -0.3, 0.4, -0.1])).fit([[1.0, 0.0, 1.0]], [1])
    np.testing.assert_allclose(model.w_, [0.7, 0.2, 0.4, 0.4])
    assert model.n_updates_ == 1
    assert model.converged_
    # эпоха 1 — коррекция; эпоха 2 — чистая подтверждающая
    assert model.epochs_ == 2
    assert model.history_[0]["n_errors"] == 1
    assert model.history_[1]["n_errors"] == 0


def test_no_update_when_prediction_correct() -> None:
    """Верный прогноз — веса не трогаем (правило Розеблатта, не SGD)."""
    w_init = np.array([0.5, 1.0, 0.0, 0.0])
    model = Perceptron(eta=1.0, w_init=w_init).fit([[1.0, 0.0, 0.0]], [1])
    np.testing.assert_array_equal(model.w_, w_init)
    assert model.n_updates_ == 0
    assert model.converged_ and model.epochs_ == 1


def test_bias_weight_is_updated_too() -> None:
    """Порог w0 — вес константного входа 1 и корректируется тем же правилом."""
    model = Perceptron(eta=0.5, w_init=np.array([0.4, 0.0, 0.0, 0.0])).fit([[0.0, 0.0, 0.0]], [0])
    # z = w0 = 0.4 > 0 -> y=1 != t=0 -> w0 := 0.4 - 0.5
    assert model.w_[0] == pytest.approx(-0.1)
    np.testing.assert_allclose(model.w_[1:], [0.0, 0.0, 0.0])


def test_w_init_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="не соответствует"):
        Perceptron(eta=1.0, w_init=np.zeros(4)).fit(
            np.zeros((1, 2)), [1]  # 2 признака -> нужно 3 веса, а передано 4
        )


# ------------------------------------------------- сходимость / неразделимость


def test_learns_and_function() -> None:
    """Классика: И-функция линейно разделима, перцептрон обязан научиться."""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 0, 0, 1])
    model = Perceptron(eta=1.0, epochs_max=50).fit(X, y)
    assert model.converged_
    assert model.score(X, y) == 1.0


def test_xor_not_separable_reports_no_convergence() -> None:
    """XOR линейно неразделим: лимит эпох — честная диагностика (нюанс №5)."""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    model = Perceptron(eta=1.0, epochs_max=25).fit(X, y)
    assert not model.converged_
    assert model.epochs_ == 25  # упёрлись в лимит
    assert model.score(X, y) < 1.0


def test_epochs_max_stops_training_early() -> None:
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    model = Perceptron(eta=0.1, epochs_max=3).fit(X, y)
    assert model.epochs_ == 3
    assert len(model.history_) == 3


# ---------------------------------------------------------------- трассировка


def test_history_records_every_presentation() -> None:
    """Трассировка «изнутри»: каждая эпоха — по записи на каждый объект."""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    model = Perceptron(eta=1.0, epochs_max=2).fit(X, y)
    assert len(model.history_) == 2
    for epoch in model.history_:
        assert len(epoch["records"]) == len(X)
        for record in epoch["records"]:
            assert set(record) == {
                "epoch",
                "index",
                "x",
                "z",
                "predicted",
                "target",
                "error",
                "w_after",
            }
            assert record["epoch"] == epoch["epoch"]
    total_errors = sum(epoch["n_errors"] for epoch in model.history_)
    assert total_errors == model.n_updates_


def test_history_epochs_are_numbered_from_one() -> None:
    X = np.array([[1.0, 0.0], [0.0, 1.0]])
    y = np.array([1, 1])
    model = Perceptron(eta=1.0, epochs_max=5).fit(X, y)
    assert [epoch["epoch"] for epoch in model.history_] == list(range(1, model.epochs_ + 1))


# ---------------------------------------------------------------- валидации


def test_validation_errors_are_clear() -> None:
    X = np.array([[0.0, 1.0]])
    with pytest.raises(ValueError, match="eta"):
        Perceptron(eta=0.0)
    with pytest.raises(ValueError, match="epochs_max"):
        Perceptron(epochs_max=0)
    with pytest.raises(ValueError, match="разной длины"):
        Perceptron().fit(X, np.array([1, 0]))
    with pytest.raises(ValueError, match="метки должны быть 0/1"):
        Perceptron().fit(X, [2])
    with pytest.raises(RuntimeError, match="не обучена"):
        Perceptron().predict(X)


def test_score_length_mismatch_raises() -> None:
    X = np.array([[0.0, 1.0]])
    model = Perceptron(eta=1.0).fit(X, [1])
    with pytest.raises(ValueError, match="разной длины"):
        model.score(X, np.array([1, 0]))
