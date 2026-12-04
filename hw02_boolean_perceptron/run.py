"""HW-02 «Булева функция» (однослойный перцептрон): запуск решения.

В коде НЕТ ни одного числа из условия: η, стартовые веса, обучающие выборки и
тестовые точки читаются из YAML-конфига. Хочешь другую выборку или другие
стартовые веса — правь configs/hw02.yaml, код не меняется.

Вариант A карточки: собственная реализация перцептрона в nnlib.models.perceptron
с трассировкой каждого предъявления, логический анализ булевой функции и
вспомогательная сверка со sklearn (sklearn не принимает стартовые веса, поэтому
сверяется поведение — точность на train и прогноз тестовой точки, — а не веса).

Запуск:
    python hw02_boolean_perceptron/run.py                     # все варианты
    python hw02_boolean_perceptron/run.py --variant page1    # один вариант
    python hw02_boolean_perceptron/run.py --config путь/к/другому.yaml
"""

from __future__ import annotations

import argparse
import itertools
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from nnlib.data.loaders import load_dataset
from nnlib.models.perceptron import Perceptron
from nnlib.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "hw02.yaml"

TRUTH = {1: "1", 0: "0"}


def weights_from_config(initial_weights: Any, n_features: int, what: str) -> np.ndarray:
    """Словарь {w0: ..., w1: ..., ...} -> вектор [w0, w1, ..., wn].

    w0 — порог (вес константного входа), wi — вес признака xi (i = 1..n).
    Ключи проверяются: ровно w0 и w1..wn, иначе конфиг не согласован с числом
    признаков.
    """
    if not isinstance(initial_weights, dict):
        msg = f"{what}.initial_weights: ожидается словарь w0..w{n_features}"
        raise ValueError(msg)
    expected = [f"w{i}" for i in range(n_features + 1)]
    missing = [key for key in expected if key not in initial_weights]
    extra = [key for key in initial_weights if key not in expected]
    if missing or extra:
        detail = []
        if missing:
            detail.append(f"нет ключей {missing}")
        if extra:
            detail.append(f"лишние ключи {extra}")
        msg = f"{what}.initial_weights: {', '.join(detail)} (ожидаются {expected})"
        raise ValueError(msg)
    return np.array([float(initial_weights[key]) for key in expected])


def load_variants(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Конфиг hw02 -> словарь {имя варианта: готовые к обучению параметры}."""
    training_cfg = cfg.get("training")
    if not isinstance(training_cfg, dict):
        msg = "В конфиге нет блока training (epochs_max, threshold_at_zero)"
        raise ValueError(msg)

    variants_cfg = cfg.get("variants")
    if not isinstance(variants_cfg, dict) or not variants_cfg:
        msg = "В конфиге нет блока variants (наборы параметров задания)"
        raise ValueError(msg)

    variants: dict[str, dict[str, Any]] = {}
    for name, vcfg in variants_cfg.items():
        if not isinstance(vcfg, dict):
            msg = f"variants.{name}: ожидается словарь с eta/initial_weights/data"
            raise ValueError(msg)
        X_train, y_train, X_test = load_dataset(vcfg["data"])
        n_features = X_train.shape[1]
        variants[name] = {
            "eta": float(vcfg["eta"]),
            "w_init": weights_from_config(
                vcfg.get("initial_weights"), n_features, f"variants.{name}"
            ),
            "epochs_max": int(training_cfg["epochs_max"]),
            "threshold_at_zero": int(training_cfg["threshold_at_zero"]),
            "feature_names": [str(f) for f in vcfg["data"]["features"]],
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
        }
    return variants


def solve_variant(variant: dict[str, Any]) -> dict[str, Any]:
    """Обучить перцептрон варианта и вернуть всё нужное для отчёта и ноутбука."""
    model = Perceptron(
        eta=variant["eta"],
        w_init=variant["w_init"],
        epochs_max=variant["epochs_max"],
        threshold_at_zero=variant["threshold_at_zero"],
    ).fit(variant["X_train"], variant["y_train"])
    return {
        "model": model,
        "history": model.history_,
        "epochs": model.epochs_,
        "n_updates": model.n_updates_,
        "converged": model.converged_,
        "train_score": model.score(variant["X_train"], variant["y_train"]),
        "test_predictions": model.predict(variant["X_test"]),
    }


def is_linearly_separable(X: np.ndarray, y: np.ndarray, max_iter: int = 10000) -> bool:
    """Проверка разделимости эталонным sklearn-перцептроном (независимая).

    sklearn.Perceptron — то же правило Розеблатта: на разделимой выборке он
    сходится к нулевой ошибке, на неразделимой упирается в max_iter.
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Perceptron as SkPerceptron

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sk = SkPerceptron(max_iter=max_iter, tol=None, random_state=0).fit(X, y)
    return sk.score(X, y) == 1.0


def consistent_boolean_functions(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
) -> list[dict[str, Any]]:
    """Логический анализ: все булевы функции, согласные с обучающей выборкой.

    Перебираем все 2^(2^n) булевых функций n аргументов и оставляём те, что
    не противоречат известным значениям. Для каждой — её значение на тестовых
    точках и линейная разделимость (эталонный sklearn). Отвечает на вопрос
    карточки: определяют ли ДАННЫЕ ответ однозначно, или его определяет
    траектория обучения (η и стартовые веса).
    """
    n = X_train.shape[1]
    n_points = 2**n
    all_points = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)
    # позиция каждой обучающей строки в полном переборе всех наборов аргументов
    row_index = {(tuple(map(int, row))): i for i, row in enumerate(all_points)}
    train_positions = [row_index[tuple(map(int, row))] for row in X_train]

    functions: list[dict[str, Any]] = []
    for mask in range(2**n_points):
        table = np.array([(mask >> i) & 1 for i in range(n_points)], dtype=int)
        if not np.array_equal(table[train_positions], y_train):
            continue  # противоречит хотя бы одному известному значению
        functions.append(
            {
                "table": table,
                "f_test": table[[row_index[tuple(map(int, row))] for row in X_test]],
                "separable": is_linearly_separable(all_points, table),
            }
        )
    return functions


def sklearn_cross_check(variant: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Сверка со sklearn по поведению (стартовые веса туда передать нельзя)."""
    from sklearn.linear_model import Perceptron as SkPerceptron

    sk = SkPerceptron(eta0=variant["eta"], max_iter=variant["epochs_max"], tol=None, random_state=0)
    sk.fit(variant["X_train"], variant["y_train"])
    sk_train = sk.predict(variant["X_train"])
    sk_test = sk.predict(variant["X_test"])
    our_train = result["model"].predict(variant["X_train"])
    return {
        "sk_train": sk_train,
        "sk_test": sk_test,
        "train_agree": bool(np.array_equal(sk_train, our_train)),
        "test_agree": bool(np.array_equal(sk_test, result["test_predictions"])),
        "sk_train_score": sk.score(variant["X_train"], variant["y_train"]),
    }


def _fmt_x(x: np.ndarray, names: list[str]) -> str:
    return ", ".join(f"{name}={int(value)}" for name, value in zip(names, x, strict=True))


def _fmt_w(w: np.ndarray) -> str:
    return "(" + ", ".join(f"{value:.3g}" for value in w) + ")"


def print_report(
    name: str,
    variant: dict[str, Any],
    result: dict[str, Any],
    logical: list[dict[str, Any]],
    sk: dict[str, Any],
) -> None:
    """Человекочитаемый разбор: каждая коррекция весов и почему ответ такой."""
    names = variant["feature_names"]
    print(f"\n{'=' * 72}\nHW-02 «Булева функция», вариант {name} — однослойный перцептрон")
    print(f"{'=' * 72}")
    print(
        f"eta={variant['eta']}, стартовые веса (w0, w1..wn)={_fmt_w(variant['w_init'])}, "
        f"порог при z=0 -> {variant['threshold_at_zero']}"
    )
    print(f"Обучающая выборка: {len(variant['y_train'])} известных значений функции")

    print("\nКоррекции весов (только при ошибке — правило Розеблатта):")
    for epoch in result["history"]:
        for record in epoch["records"]:
            if not record["error"]:
                continue
            print(
                f"  эпоха {epoch['epoch']}, пример {record['index']} "
                f"({_fmt_x(record['x'], names)}): t={record['target']}, y={record['predicted']} "
                f"-> w := {_fmt_w(record['w_after'])}"
            )

    print(
        f"\nИтог: эпох: {result['epochs']}, коррекций: {result['n_updates']}, "
        f"сходимость: {'да' if result['converged'] else 'НЕТ'}; "
        f"точность на train: {result['train_score']:.3f}; веса: {_fmt_w(result['model'].w_)}"
    )

    for point, prediction in zip(variant["X_test"], result["test_predictions"], strict=True):
        print(f"Ответ для ({_fmt_x(point, names)}): {TRUTH[int(prediction)]}")

    n_sep = sum(1 for f in logical if f["separable"])
    test_values = sorted({int(v) for f in logical if f["separable"] for v in f["f_test"]})
    print(
        f"\nЛогический анализ: с train согласованы {len(logical)} булевых функций; "
        f"из них линейно разделимых (достижимы для однослойного перцептрона): {n_sep}. "
        f"Значения на тестовой точке у разделимых: {test_values}. "
        + (
            "Данные однозначно определяют ответ."
            if len(test_values) == 1
            else "Данные НЕ определяют ответ однозначно — его определяет траектория обучения."
        )
    )
    print(
        f"Сверка со sklearn (eta0={variant['eta']}): точность sklearn на train "
        f"{sk['sk_train_score']:.3f}; прогнозы на train {'СОВПАЛИ' if sk['train_agree'] else 'РАЗОШЛИСЬ'}, "
        f"на тесте {'СОВПАЛИ' if sk['test_agree'] else 'РАЗОШЛИСЬ'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HW-02: перцептрон «Булева функция» из YAML-конфига"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="путь к YAML-конфигу (по умолчанию configs/hw02.yaml)",
    )
    parser.add_argument("--variant", help="имя одного варианта из конфига (по умолчанию — все)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    variants = load_variants(cfg)
    if args.variant is not None:
        if args.variant not in variants:
            known = ", ".join(variants)
            msg = f"Нет варианта '{args.variant}' в конфиге. Доступны: {known}"
            raise SystemExit(msg)
        variants = {args.variant: variants[args.variant]}

    for name, variant in variants.items():
        result = solve_variant(variant)
        logical = consistent_boolean_functions(
            variant["X_train"], variant["y_train"], variant["X_test"]
        )
        sk = sklearn_cross_check(variant, result)
        print_report(name, variant, result, logical, sk)


if __name__ == "__main__":
    main()
