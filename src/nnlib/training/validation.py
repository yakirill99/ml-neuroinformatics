"""Оценка качества без утечки данных: leave-one-out для маленьких выборок."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def leave_one_out_predict(
    make_model: Callable[[], object], X: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Прогнозы leave-one-out: preds[i] — прогноз объекта i моделью без него.

    make_model — фабрика без аргументов, возвращающая НОВУЮ модель с
    fit/predict. Каждый раз обучаем заново: если переиспользовать одну
    модель, объект «видел» сам себя и оценка будет завышена.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n = len(X)
    if n == 0:
        msg = "Пустая выборка"
        raise ValueError(msg)

    preds = np.empty(n, dtype=y.dtype)
    for i in range(n):
        mask = np.arange(n) != i
        model = make_model().fit(X[mask], y[mask])
        preds[i] = model.predict(X[i : i + 1])[0]
    return preds


def leave_one_out_accuracy(make_model: Callable[[], object], X: np.ndarray, y: np.ndarray) -> float:
    """Точность leave-one-out на выборке (X, y).

    Нормализация при этом тоже должна считаться по n-1 оставшимся объектам
    (это делает вызывающий код внутри фабрики — см. hw01_movie_knn/run.py).
    """
    return float((leave_one_out_predict(make_model, X, y) == np.asarray(y)).mean())
