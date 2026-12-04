"""Тесты MaxAbsScaler — третьего типа нормализации (разведка hw03).

Свойства, важные для задания: параметры считаются ТОЛЬКО по обучающей
выборке и затем применяются к тестовым точкам; масштаб сохраняет пропорции
и ноль; нулевой максимум — ошибка конфига, а не тихое деление на ноль.
"""

import numpy as np
import pytest

from nnlib.data.normalization import MaxAbsScaler, make_scaler


def test_maxabs_scales_by_train_maximum() -> None:
    X_train = np.array([[21.0, 2000.0], [71.0, 70000.0]])
    scaler = MaxAbsScaler().fit(X_train)
    np.testing.assert_allclose(scaler.max_, [71.0, 70000.0])
    np.testing.assert_allclose(scaler.transform(X_train), [[21 / 71, 2000 / 70000], [1.0, 1.0]])


def test_maxabs_uses_train_params_for_test_rows() -> None:
    """Тестовая точка трансформируется параметрами train — подмешивать её нельзя."""
    scaler = MaxAbsScaler().fit(np.array([[2.0, 10.0], [4.0, 20.0]]))
    np.testing.assert_allclose(scaler.transform(np.array([[8.0, 40.0]])), [[2.0, 2.0]])


def test_maxabs_zero_maximum_raises() -> None:
    scaler = MaxAbsScaler().fit(np.array([[0.0, 5.0], [0.0, 7.0]]))
    with pytest.raises(ValueError, match="Нулевой максимум"):
        scaler.transform(np.array([[1.0, 1.0]]))


def test_transform_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="Сначала вызовите fit"):
        MaxAbsScaler().transform(np.array([[1.0]]))


def test_maxabs_registered_in_make_scaler() -> None:
    assert isinstance(make_scaler("maxabs"), MaxAbsScaler)
