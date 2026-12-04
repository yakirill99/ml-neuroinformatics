"""Тесты конфига hw02 и сквозного прогона перцептрона на данных условия.

Числа условия здесь не хардкодятся: тесты читают configs/hw02.yaml и
проверяют СТРУКТУРУ (ключи, согласованность весов и признаков) и СВОЙСТВА
обучения (сходимость, точность на train, бинарность прогнозов) — но не
конкретные ответы: ответы — результат прогона, а не условие.
"""

from pathlib import Path

import numpy as np

from nnlib.data.loaders import load_dataset
from nnlib.models.perceptron import Perceptron
from nnlib.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _hw02_config() -> dict:
    return load_config(REPO_ROOT / "configs" / "hw02.yaml")


def _w_init(vcfg: dict) -> np.ndarray:
    """Вектор весов [w0, w1..wn] в том же порядке, что и в run.py."""
    return np.array([float(vcfg["initial_weights"][f"w{i}"]) for i in range(_n_features(vcfg) + 1)])


def _n_features(vcfg: dict) -> int:
    return len(vcfg["data"]["features"])


def test_hw02_config_structure() -> None:
    """Структура конфига hw02: какие бы данные ни подставили, ключи стабильны."""
    cfg = _hw02_config()

    training = cfg["training"]
    assert isinstance(training["epochs_max"], int) and training["epochs_max"] >= 1
    assert training["threshold_at_zero"] in (0, 1)

    variants = cfg["variants"]
    assert isinstance(variants, dict) and len(variants) >= 1
    for name, vcfg in variants.items():
        assert float(vcfg["eta"]) > 0, f"variants.{name}: eta должна быть > 0"

        data = vcfg["data"]
        n = _n_features(vcfg)
        expected_keys = {f"w{i}" for i in range(n + 1)}
        assert (
            set(vcfg["initial_weights"]) == expected_keys
        ), f"variants.{name}: веса должны быть w0..w{n}}}"
        assert len(data["train"]) >= 2
        assert len(data["test"]) >= 1
        for row in data["train"]:
            assert set(data["features"]) <= set(row)
            assert data["target"] in row
        for row in data["test"]:
            assert set(data["features"]) <= set(row)


def test_hw02_every_variant_converges_and_fits_train() -> None:
    """Сквозной прогон: каждый вариант условия обучается до нуля ошибок.

    Это свойство ЛИНЕЙНОЙ РАЗДЕЛИМОСТИ данных условия (нюанс №5 карточки):
    если в конфиг подставят неразделимую выборку, тест честно покраснеет.
    """
    cfg = _hw02_config()
    training = cfg["training"]
    for name, vcfg in cfg["variants"].items():
        X_train, y_train, X_test = load_dataset(vcfg["data"])
        model = Perceptron(
            eta=float(vcfg["eta"]),
            w_init=_w_init(vcfg),
            epochs_max=training["epochs_max"],
            threshold_at_zero=training["threshold_at_zero"],
        ).fit(X_train, y_train)

        assert model.converged_, f"variants.{name}: не сошлось"
        assert model.score(X_train, y_train) == 1.0, f"variants.{name}: ошибки на train"
        assert set(model.predict(X_test)) <= {0, 1}


def test_hw02_training_is_deterministic() -> None:
    """Детерминированность: два прогона дают идентичные веса и прогнозы."""
    cfg = _hw02_config()
    training = cfg["training"]
    for _name, vcfg in cfg["variants"].items():
        X_train, y_train, X_test = load_dataset(vcfg["data"])
        results = []
        for _ in range(2):
            model = Perceptron(
                eta=float(vcfg["eta"]),
                w_init=_w_init(vcfg),
                epochs_max=training["epochs_max"],
                threshold_at_zero=training["threshold_at_zero"],
            ).fit(X_train, y_train)
            results.append((model.w_.copy(), model.epochs_, model.predict(X_test)))
        (w1, e1, p1), (w2, e2, p2) = results
        np.testing.assert_array_equal(w1, w2)
        assert e1 == e2
        np.testing.assert_array_equal(p1, p2)
