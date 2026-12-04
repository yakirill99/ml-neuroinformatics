"""HW-01 «Выбор фильма» (kNN): запуск решения.

В коде НЕТ ни одного числа из условия: данные, k, метрика и тип
нормализации читаются из YAML-конфига. Хочешь другой набор фильмов,
другое k или вариант нормализации — правь configs/hw01.yaml.

Запуск:
    python hw01_movie_knn/run.py                # configs/hw01.yaml
    python hw01_movie_knn/run.py --config путь/к/другому.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from nnlib.data.loaders import load_dataset
from nnlib.data.normalization import make_scaler
from nnlib.models.knn import KNNClassifier
from nnlib.training.validation import leave_one_out_predict
from nnlib.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "hw01.yaml"

LIKED = {1: "Да", 0: "Нет"}


class ScaledKNN:
    """kNN вместе с нормализацией как единый «конвейер».

    Параметры масштаба считаются по объектам, переданным в fit, — это же
    поведение нужно и в leave-one-out: каждый фолд нормализует по своим
    12 объектам, исключённый фильм не участвует (нюанс №1 карточки).
    """

    def __init__(self, k: int, metric: str, normalization: str) -> None:
        self.k = k
        self.metric = metric
        self.normalization = normalization
        self.scaler_: Any = None
        self.model_: KNNClassifier | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> ScaledKNN:
        self.scaler_ = make_scaler(self.normalization).fit(X)
        self.model_ = KNNClassifier(k=self.k, metric=self.metric).fit(self.scaler_.transform(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None and self.scaler_ is not None
        return self.model_.predict(self.scaler_.transform(X))


def solve(cfg: dict[str, Any]) -> dict[str, Any]:
    """Полный конвейер задания. Возвращает всё нужное для отчёта и тестов."""
    knn_cfg = cfg["knn"]
    X_train, y_train, X_test = load_dataset(cfg["data"])

    scaler = make_scaler(knn_cfg["normalization"]).fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = KNNClassifier(k=knn_cfg["k"], metric=knn_cfg["metric"]).fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)

    # Детали по каждой тестовой точке: соседи, расстояния, голоса.
    neighbors_info: list[dict[str, Any]] = []
    for i, point in enumerate(X_test_scaled):
        distances, indices = model.kneighbors(point[None, :])
        votes = y_train[indices[0]]
        neighbors_info.append(
            {
                "point_raw": X_test[i],
                "point_scaled": point,
                "indices": indices[0],
                "distances": distances[0],
                "votes": votes,
                "n_liked": int((votes == 1).sum()),
                "n_disliked": int((votes == 0).sum()),
            }
        )

    # Leave-one-out по train: в каждом фолде нормализация и модель заново.
    def make_model() -> ScaledKNN:
        return ScaledKNN(knn_cfg["k"], knn_cfg["metric"], knn_cfg["normalization"])

    loo_preds = leave_one_out_predict(make_model, X_train, y_train)
    loo_correct = int((loo_preds == y_train).sum())

    return {
        "k": knn_cfg["k"],
        "metric": knn_cfg["metric"],
        "normalization": knn_cfg["normalization"],
        "feature_names": list(cfg["data"]["features"]),
        "X_train": X_train,
        "y_train": y_train,
        "X_train_scaled": X_train_scaled,
        "X_test": X_test,
        "X_test_scaled": X_test_scaled,
        "predictions": predictions,
        "neighbors": neighbors_info,
        "loo_correct": loo_correct,
        "loo_total": len(y_train),
        "loo_accuracy": loo_correct / len(y_train),
    }


def sklearn_cross_check(cfg: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Независимая сверка со sklearn (часть варианта A).

    Тот же конфиг подаётся в эталонные MinMaxScaler / StandardScaler и
    KNeighborsClassifier. При совпадении прогнозов своя реализация
    подтверждена «черным ящиком».
    """
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    X_train, y_train, X_test = result["X_train"], result["y_train"], result["X_test"]

    scaler = {
        "minmax": MinMaxScaler,
        "zscore": StandardScaler,
    }.get(result["normalization"])
    if scaler is not None:
        sk_scaler = scaler().fit(X_train)
        X_train_t, X_test_t = sk_scaler.transform(X_train), sk_scaler.transform(X_test)
    else:  # none — контрпример без нормализации, масштабировать нечего
        X_train_t, X_test_t = X_train, X_test

    sk_model = KNeighborsClassifier(n_neighbors=result["k"], metric=result["metric"]).fit(
        X_train_t, y_train
    )
    sk_predictions = sk_model.predict(X_test_t)
    agree = bool(np.array_equal(sk_predictions, result["predictions"]))
    return {"predictions": sk_predictions, "agree": agree}


def print_report(result: dict[str, Any], cross_check: dict[str, Any]) -> None:
    """Человекочитаемый вывод решения (какого соседа увидел метод и почему)."""
    features = result["feature_names"]
    print("HW-01 «Выбор фильма» — kNN (данные из configs/hw01.yaml)")
    print(
        f"train: {len(result['y_train'])} фильмов, test: {len(result['predictions'])} точки, "
        f"k={result['k']}, нормализация={result['normalization']}, метрика={result['metric']}"
    )

    for i, info in enumerate(result["neighbors"]):
        point = ", ".join(
            f"{name}={value:g}" for name, value in zip(features, info["point_raw"], strict=True)
        )
        print(f"\nТестовая точка {i + 1}: {point}")
        print(f"  {result['k']} ближайших соседа (расстояние в нормализованном пространстве):")
        for rank, (idx, dist) in enumerate(zip(info["indices"], info["distances"], strict=True)):
            neighbor = ", ".join(
                f"{name}={value:g}"
                for name, value in zip(features, result["X_train"][idx], strict=True)
            )
            print(
                f"    #{rank + 1}: {neighbor} -> {LIKED[result['y_train'][idx]]} " f"(d={dist:.4f})"
            )
        print(
            f"  Голоса: Да={info['n_liked']}, Нет={info['n_disliked']} "
            f"-> прогноз: {LIKED[result['predictions'][i]]}"
        )

    print(
        f"\nLeave-one-out на train: {result['loo_accuracy']:.3f} "
        f"({result['loo_correct']}/{result['loo_total']})"
    )
    sk_preds = ", ".join(LIKED[int(p)] for p in cross_check["predictions"])
    print(
        f"Сверка со sklearn: прогнозы {'СОВПАЛИ' if cross_check['agree'] else 'РАЗОШЛИСЬ'} "
        f"(sklearn: {sk_preds})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="HW-01: kNN «Выбор фильма» из YAML-конфига")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="путь к YAML-конфигу (по умолчанию configs/hw01.yaml)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = solve(cfg)
    cross_check = sklearn_cross_check(cfg, result)
    print_report(result, cross_check)


if __name__ == "__main__":
    main()
