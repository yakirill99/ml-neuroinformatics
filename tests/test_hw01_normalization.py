"""Тесты нормализации: параметры считаются только по train (нюанс №1 карточки)."""

import numpy as np
import pytest

from nnlib.data.normalization import IdentityScaler, MinMaxScaler, ZScoreScaler, make_scaler


def test_minmax_train_maps_into_unit_square() -> None:
    X = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 15.0]])
    X_scaled = MinMaxScaler().fit_transform(X)
    assert X_scaled.min() == 0.0
    assert X_scaled.max() == 1.0
    # первая колонка: (5-0)/(10-0) = 0.5
    np.testing.assert_allclose(X_scaled[:, 0], [0.0, 0.5, 1.0])


def test_minmax_uses_train_params_for_new_points() -> None:
    X_train = np.array([[0.0], [10.0]])
    scaler = MinMaxScaler().fit(X_train)
    # новая точка вне диапазона train выходит за [0; 1] — параметры train фиксируются
    np.testing.assert_allclose(scaler.transform([[20.0]]), [[2.0]])
    np.testing.assert_allclose(scaler.transform([[-5.0]]), [[-0.5]])


def test_minmax_fit_and_transform_are_separated() -> None:
    """fit по train, transform по test: параметры не пересчитываются."""
    scaler = MinMaxScaler().fit(np.array([[0.0], [2.0]]))
    scaler.transform(np.array([[100.0], [200.0]]))  # «тест» не должен менять параметры
    np.testing.assert_allclose(scaler.transform([[1.0]]), [[0.5]])


def test_minmax_zero_span_feature_raises() -> None:
    scaler = MinMaxScaler().fit(np.array([[1.0], [1.0], [1.0]]))
    with pytest.raises(ValueError, match="разброс"):
        scaler.transform(np.array([[1.0]]))


def test_zscore_centers_and_scales() -> None:
    X = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])
    X_scaled = ZScoreScaler().fit_transform(X)
    np.testing.assert_allclose(X_scaled.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(X_scaled.std(axis=0), 1.0, atol=1e-12)


def test_zscore_zero_std_raises() -> None:
    scaler = ZScoreScaler().fit(np.array([[7.0], [7.0]]))
    with pytest.raises(ValueError, match="разброс"):
        scaler.transform(np.array([[7.0]]))


def test_identity_returns_data_unchanged() -> None:
    X = np.array([[9.8, 1986.0], [2.0, 1990.0]])
    np.testing.assert_array_equal(IdentityScaler().fit_transform(X), X)


@pytest.mark.parametrize("name,cls", [("minmax", MinMaxScaler), ("zscore", ZScoreScaler)])
def test_make_scaler_known_names(name: str, cls: type) -> None:
    assert isinstance(make_scaler(name), cls)


def test_make_scaler_none_is_identity() -> None:
    assert isinstance(make_scaler("none"), IdentityScaler)


def test_make_scaler_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="Неизвестная нормализация"):
        make_scaler("log1p")


def test_scaler_transform_without_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        MinMaxScaler().transform([[1.0]])
    with pytest.raises(RuntimeError, match="fit"):
        ZScoreScaler().transform([[1.0]])
