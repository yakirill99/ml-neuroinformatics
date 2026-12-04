"""Тесты конфига hw03 и сквозного прогона нейрона на данных условия.

Числа условия здесь не хардкодятся: тесты читают configs/hw03.yaml и
проверяют СТРУКТУРУ (ключи, согласованность весов и признаков, политики) и
СВОЙСТВА решения (детерминированность, параметры нормализации только по
train, бинарность прогнозов) — но не конкретные ответы: ответы — результат
прогона, а не условие. Тесты собирают конвейер из примитивов nnlib, как и
тесты hw02: зависимость от run.py не нужна.
"""

from pathlib import Path
from typing import Any

import numpy as np

from nnlib.data.loaders import load_dataset
from nnlib.data.normalization import MinMaxScaler, make_scaler
from nnlib.models.delta_neuron import ACTIVATIONS, DeltaNeuron
from nnlib.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _hw03_config() -> dict:
    return load_config(REPO_ROOT / "configs" / "hw03.yaml")


def _n_features(vcfg: dict) -> int:
    return len(vcfg["data"]["features"])


def _w_init(vcfg: dict) -> np.ndarray:
    """Вектор весов [w0, w1..wn] в том же порядке, что и в run.py."""
    return np.array([float(vcfg["initial_weights"][f"w{i}"]) for i in range(_n_features(vcfg) + 1)])


def _solve(vcfg: dict, training: dict) -> dict[str, Any]:
    """Мини-конвейер как в run.py: нормализация по train -> обучение -> прогноз."""
    X_train, y_train, X_test = load_dataset(vcfg["data"])
    scaler = make_scaler(training["normalization"])
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = DeltaNeuron(
        str(vcfg["activation"]),
        eta=float(vcfg["eta"]),
        w_init=_w_init(vcfg),
        epochs=int(training["epochs"]),
    ).fit(X_train_scaled, y_train)
    return {
        "scaler": scaler,
        "model": model,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "test_predictions": model.predict(X_test_scaled, float(training["prediction_threshold"])),
        "test_probas": model.predict_proba(X_test_scaled),
    }


def test_hw03_config_structure() -> None:
    """Структура конфига hw03: какие бы данные ни подставили, ключи стабильны."""
    cfg = _hw03_config()

    training = cfg["training"]
    assert isinstance(training["epochs"], int) and training["epochs"] >= 1
    assert 0.0 < float(training["prediction_threshold"]) < 1.0
    assert training["normalization"] in {"minmax", "zscore", "maxabs", "none"}

    variants = cfg["variants"]
    assert isinstance(variants, dict) and len(variants) >= 1
    for name, vcfg in variants.items():
        assert vcfg["activation"] in ACTIVATIONS, f"variants.{name}: неизвестная активация"
        assert float(vcfg["eta"]) > 0, f"variants.{name}: eta должна быть > 0"

        data = vcfg["data"]
        expected_keys = {f"w{i}" for i in range(_n_features(vcfg) + 1)}
        assert (
            set(vcfg["initial_weights"]) == expected_keys
        ), f"variants.{name}: веса должны быть {sorted(expected_keys)}"
        assert len(data["train"]) >= 2
        assert len(data["test"]) >= 1
        for row in data["train"]:
            assert set(data["features"]) <= set(row)
            assert data["target"] in row
        for row in data["test"]:
            assert set(data["features"]) <= set(row)


def test_hw03_page2_test_point_is_in_train() -> None:
    """Задокументированный факт условия (нюанс №6 карточки): тест стр. 2 совпадает
    с её 13-й обучающей строкой с меткой «Да». Если в конфиг подставят другие
    данные — тест честно сообщит, что свойство перестало выполняться."""
    page2 = _hw03_config()["variants"]["page2"]
    features = page2["data"]["features"]
    test_row = page2["data"]["test"][0]
    match = [row for row in page2["data"]["train"] if all(row[f] == test_row[f] for f in features)]
    assert len(match) == 1, "тестовая точка page2 должна совпадать ровно с одной строкой train"
    assert match[0][page2["data"]["target"]] is True


def test_hw03_scaling_params_come_from_train_only() -> None:
    """Параметры нормализации считаются ТОЛЬКО по train (нюанс №1 карточки)."""
    cfg = _hw03_config()
    training = cfg["training"]
    if training["normalization"] != "minmax":
        return
    for name, vcfg in cfg["variants"].items():
        result = _solve(vcfg, training)
        scaler: MinMaxScaler = result["scaler"]
        np.testing.assert_allclose(scaler.min_, result["X_train"].min(axis=0), err_msg=name)
        np.testing.assert_allclose(scaler.max_, result["X_train"].max(axis=0), err_msg=name)
        # тестовая точка нормализована параметрами train, а не «своя» шкала
        expected_test = (result["X_test"] - scaler.min_) / (scaler.max_ - scaler.min_)
        np.testing.assert_allclose(result["X_test_scaled"], expected_test, err_msg=name)


def test_hw03_every_variant_predicts_binary_and_scores() -> None:
    """Сквозной прогон: каждый вариант даёт бинарный прогноз и корректные поля."""
    cfg = _hw03_config()
    training = cfg["training"]
    for name, vcfg in cfg["variants"].items():
        result = _solve(vcfg, training)
        assert set(result["test_predictions"]) <= {0, 1}, f"variants.{name}: прогноз не 0/1"
        assert (
            0.0 <= float(result["test_probas"].min()) <= float(result["test_probas"].max())
        ), f"variants.{name}: активация вне диапазона"
        assert result["model"].epochs_ == int(
            training["epochs"]
        ), f"variants.{name}: число проходов не из конфига"
        assert result["model"].n_updates_ <= int(training["epochs"]) * len(
            result["y_train"]
        ), f"variants.{name}: обновлений больше предъявлений"


def test_hw03_training_is_deterministic() -> None:
    """Детерминированность: два прогона дают идентичные веса и прогнозы."""
    cfg = _hw03_config()
    training = cfg["training"]
    for _name, vcfg in cfg["variants"].items():
        results = []
        for _ in range(2):
            result = _solve(vcfg, training)
            results.append(
                (
                    result["model"].w_.copy(),
                    result["test_probas"].copy(),
                    result["test_predictions"].copy(),
                )
            )
        (w1, p1, c1), (w2, p2, c2) = results
        np.testing.assert_array_equal(w1, w2)
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_array_equal(c1, c2)


def test_hw03_make_scaler_supports_configured_kind() -> None:
    """Нормализация из конфига создаётся фабрикой (registration-контракт)."""
    assert make_scaler(_hw03_config()["training"]["normalization"]) is not None
