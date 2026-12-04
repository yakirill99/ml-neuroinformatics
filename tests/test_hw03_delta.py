"""Тесты нейрона с дельта-правилом и активаций sigmoid/ReLU.

Каждый тест фиксирует поведение, о котором договорились в карточке hw03
(вариант A — «увидеть обучение изнутри»): формулы условия дословно,
обновление на каждом предъявлении (сигмоида) с «заморозкой» при z < 0
(ReLU), явная политика числа проходов, трассировка и валидации.
"""

import math

import numpy as np
import pytest

from nnlib.models.delta_neuron import DeltaNeuron, relu, sigmoid

# ---------------------------------------------------------------- активации


def test_sigmoid_matches_definition() -> None:
    for z in (-3.7, -0.2, 0.0, 0.9, 5.1):
        assert float(sigmoid(np.array([z]))[0]) == pytest.approx(1.0 / (1.0 + math.exp(-z)))


def test_sigmoid_is_numerically_stable() -> None:
    """При больших |z| экспонента не должна переполняться в NaN/inf."""
    out = sigmoid(np.array([-1000.0, 1000.0]))
    assert np.all(np.isfinite(out))
    assert out[0] == pytest.approx(0.0, abs=1e-12)
    assert out[1] == pytest.approx(1.0)


def test_relu_basics() -> None:
    np.testing.assert_array_equal(relu(np.array([-2.0, 0.0, 3.5])), [0.0, 0.0, 3.5])


# ---------------------------------------------------- дельта-правило (руками)


def test_sigmoid_update_matches_hand_computation() -> None:
    """Формула условия дословно: w += eta * σ(z) * (1−σ(z)) * (t−σ(z)) * x.

    Ручной расчёт: x=(1,2), t=1, w=(0.3, 0.4, 0.2), η=0.2.
    z = 0.3 + 0.4 + 0.4 = 1.1; σ(1.1) = 1/(1+e^-1.1) ≈ 0.750260;
    множитель σ(1−σ)(t−σ) = 0.750260·0.249740·0.249740 ≈ 0.046812.
    """
    model = DeltaNeuron("sigmoid", eta=0.2, w_init=np.array([0.3, 0.4, 0.2]), epochs=1).fit(
        [[1.0, 2.0]], [1]
    )
    z = 1.1  # noqa: F841 — для читаемости ручного расчёта ниже
    s = 1.0 / (1.0 + math.exp(-z))
    expected = 0.2 * s * (1 - s) * (1 - s)
    np.testing.assert_allclose(model.w_, [0.3, 0.4, 0.2] + np.array([1.0, 1.0, 2.0]) * expected)
    assert model.w_[0] == pytest.approx(0.3 + 0.2 * s * (1 - s) * (1 - s))
    assert model.n_updates_ == 1 and model.epochs_ == 1


def test_sigmoid_updates_even_when_prediction_correct() -> None:
    """Дельта-правило — не Розеблатт: градиент ненулевой и при верном прогнозе."""
    model = DeltaNeuron("sigmoid", eta=0.5, w_init=np.array([5.0, 1.0, 1.0]), epochs=1).fit(
        [[1.0, 1.0]], [1]
    )
    assert model.n_updates_ == 1  # a ≈ 0.993, ошибка (1−a) > 0 — шаг всё равно делается


def test_relu_update_matches_hand_computation() -> None:
    """ReLU при z ≥ 0: w += eta * (t − ReLU(z)) * x.

    Ручной расчёт: x=(1,2), t=1, w=(0.2, 0.6, 0.8), η=0.1.
    z = 0.2 + 0.6 + 1.6 = 2.4; ReLU(z) = 2.4; (t−a) = −1.4;
    приращение = 0.1·(−1.4)·(1, 1, 2) = (−0.14, −0.14, −0.28).
    """
    model = DeltaNeuron("relu", eta=0.1, w_init=np.array([0.2, 0.6, 0.8]), epochs=1).fit(
        [[1.0, 2.0]], [1]
    )
    np.testing.assert_allclose(model.w_, [0.06, 0.46, 0.52])
    record = model.history_[0]["records"][0]
    assert record["a"] == pytest.approx(2.4)
    assert record["updated"] is True


def test_relu_freezes_when_z_negative() -> None:
    """ReLU при z < 0: производная нулевая — веса не меняются (формула условия)."""
    w_init = np.array([0.2, 0.6, 0.8])
    model = DeltaNeuron("relu", eta=0.1, w_init=w_init, epochs=1).fit([[-1.0, -2.0]], [1])
    # z = 0.2 - 0.6 - 1.6 = -2.0 < 0 -> шаг не делается
    np.testing.assert_array_equal(model.w_, w_init)
    assert model.n_updates_ == 0
    record = model.history_[0]["records"][0]
    assert record["z"] == pytest.approx(-2.0)
    assert record["a"] == 0.0
    assert record["updated"] is False


def test_relu_at_zero_boundary_still_updates() -> None:
    """Граница z = 0 по условию относится к ветке обновления (z ≥ 0)."""
    model = DeltaNeuron("relu", eta=0.5, w_init=np.array([0.0, 1.0, -1.0]), epochs=1).fit(
        [[1.0, 1.0]], [1]
    )
    # z = 0 + 1 - 1 = 0 -> ветка обновления: w += 0.5 * (1-0) * (1,1,1)
    np.testing.assert_allclose(model.w_, [0.5, 1.5, -0.5])


def test_bias_weight_is_updated_too() -> None:
    """Порог w0 — вес константного входа x_0 = 1 и обновляется тем же правилом."""
    model = DeltaNeuron("sigmoid", eta=1.0, w_init=np.array([0.0, 0.0, 0.0]), epochs=1).fit(
        [[0.0, 0.0]], [1]
    )
    # z = 0, σ = 0.5: приращение = 1 * 0.5 * (1-0.5) * (1-0.5) * x_aug;
    # признаки нулевые, поэтому растёт только порог w0
    np.testing.assert_allclose(model.w_, [0.125, 0.0, 0.0])


# ------------------------------------------------------------- эпохи / трассировка


def test_epochs_is_an_explicit_policy() -> None:
    """Число проходов фиксируется явно: два прохода = две эпохи трассировки."""
    X = np.array([[0.0, 1.0], [2.0, 0.0]])
    model = DeltaNeuron("sigmoid", eta=0.2, epochs=3).fit(X, [1, 0])
    assert model.epochs_ == 3
    assert [e["epoch"] for e in model.history_] == [1, 2, 3]
    assert len(model.history_[0]["records"]) == len(X)


def test_history_records_every_presentation() -> None:
    """Трассировка «изнутри»: для каждого предъявления — z, a, ошибка, веса после."""
    X = np.array([[1.0, 2.0], [-1.0, -2.0]])
    model = DeltaNeuron("relu", eta=0.1, w_init=np.array([0.2, 0.6, 0.8]), epochs=2).fit(X, [1, 1])
    for epoch in model.history_:
        assert len(epoch["records"]) == len(X)
        for record in epoch["records"]:
            assert set(record) == {
                "epoch",
                "index",
                "x",
                "z",
                "a",
                "target",
                "error_term",
                "updated",
                "w_after",
            }
            assert record["epoch"] == epoch["epoch"]
    total = sum(e["n_updated"] for e in model.history_)
    assert total == model.n_updates_


def test_weights_evolve_incrementally_within_epoch() -> None:
    """Обновление инкрементальное: z следующего объекта считается уже новыми весами."""
    X = np.array([[10.0, 0.0], [0.0, 10.0]])
    model = DeltaNeuron("relu", eta=0.1, w_init=np.array([0.0, 1.0, 1.0]), epochs=1).fit(X, [1, 1])
    first, second = model.history_[0]["records"]
    # первый: z = 10, ошибка 1-10 = -9 -> w += 0.1 * (-9) * (1,10,0) = (-0.9,-9,0)
    assert first["z"] == pytest.approx(10.0)
    np.testing.assert_allclose(first["w_after"], [-0.9, -8.0, 1.0])
    # второй: z считается УЖЕ новыми весами: z = -0.9 + 0 + 10 = 9.1
    assert second["z"] == pytest.approx(9.1)
    assert second["updated"] is True


# ------------------------------------------------------------------ прогноз


def test_predict_and_predict_proba() -> None:
    model = DeltaNeuron("sigmoid", eta=0.1).fit(np.array([[1.0], [-1.0]]), [1, 0])
    proba = model.predict_proba(np.array([[10.0], [-10.0]]))
    assert proba[0] > 0.5 > proba[1]
    np.testing.assert_array_equal(model.predict(np.array([[10.0], [-10.0]])), [1, 0])


def test_predict_custom_threshold() -> None:
    model = DeltaNeuron("sigmoid", eta=0.1).fit([[1.0]], [1])
    x = np.array([[0.0]])
    assert model.predict(x, threshold=0.5)[0] == 1  # z = 0.25·1 > 0 → σ > 0.5
    assert model.predict(x, threshold=0.9)[0] == 0


def test_score() -> None:
    model = DeltaNeuron("sigmoid", eta=0.1).fit(np.array([[1.0], [-1.0]]), [1, 0])
    assert model.score(np.array([[1.0], [-1.0]]), np.array([1, 0])) == 1.0


# --------------------------------------------------------------- валидации


def test_validation_errors_are_clear() -> None:
    X = np.array([[0.0, 1.0]])
    with pytest.raises(ValueError, match="активация"):
        DeltaNeuron(activation="tanh")
    with pytest.raises(ValueError, match="eta"):
        DeltaNeuron(eta=0.0)
    with pytest.raises(ValueError, match="epochs"):
        DeltaNeuron(epochs=0)
    with pytest.raises(ValueError, match="разной длины"):
        DeltaNeuron().fit(X, np.array([1, 0]))
    with pytest.raises(ValueError, match="метки должны быть 0/1"):
        DeltaNeuron().fit(X, [2])
    with pytest.raises(ValueError, match="не соответствует"):
        DeltaNeuron(w_init=np.zeros(5)).fit(X, [1])
    with pytest.raises(RuntimeError, match="не обучена"):
        DeltaNeuron().predict_proba(X)
    with pytest.raises(ValueError, match="threshold"):
        DeltaNeuron().fit(X, [1]).predict(X, threshold=1.5)


def test_score_length_mismatch_raises() -> None:
    model = DeltaNeuron().fit([[1.0]], [1])
    with pytest.raises(ValueError, match="разной длины"):
        model.score([[1.0], [2.0]], np.array([1]))
