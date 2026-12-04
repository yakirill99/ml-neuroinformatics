"""Нормализация признаков.

Главное правило (нюанс №1 карточки): параметры нормализации — min/max или
mean/std — считаются ТОЛЬКО по обучающей выборке и затем применяются и к
train, и к тестовым точкам. Подмешивать тест в расчёт параметров — утечка
данных: ответ меняется, а в реальной задаче новые точки так не обрабатывают.
"""

from __future__ import annotations

import numpy as np


class MinMaxScaler:
    """Приводит каждый признак к [0; 1]: x' = (x - min) / (max - min).

    Вариант A карточки: то, что чаще всего подразумевается в заданиях с
    фразой «выполните нормализацию». Чувствителен к крайним значениям —
    min/max берутся из train, и редкий выброс растянет шкалу.
    """

    def __init__(self) -> None:
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> MinMaxScaler:
        X = np.asarray(X, dtype=float)
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("Сначала вызовите fit(X) по обучающей выборке")
        span = self.max_ - self.min_
        if np.any(span == 0):
            raise ValueError("Нулевой разброс признака: min == max — деление на ноль")
        return (np.asarray(X, dtype=float) - self.min_) / span

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class ZScoreScaler:
    """Стандартизация: x' = (x - mean) / std (ddof=0 — как в sklearn).

    Вариант B карточки: центрирует по среднему и делит на разброс. Не
    ограничивает значения отрезком [0; 1], но менее чувствительна к выбросам.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> ZScoreScaler:
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Сначала вызовите fit(X) по обучающей выборке")
        if np.any(self.std_ == 0):
            raise ValueError("Нулевой разброс признака: std == 0 — деление на ноль")
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class MaxAbsScaler:
    """Масштабирование делением на максимум train: x' = x / max_j(x).

    Третий тип нормализации для разведки устойчивости hw03 (нюанс №1
    карточки: тип в условии не задан): сохраняет пропорции внутри признака
    и ноль, но, как и MinMax, чувствителен к крайним значениям train.
    """

    def __init__(self) -> None:
        self.max_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> MaxAbsScaler:
        X = np.asarray(X, dtype=float)
        self.max_ = X.max(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.max_ is None:
            raise RuntimeError("Сначала вызовите fit(X) по обучающей выборке")
        if np.any(self.max_ == 0):
            raise ValueError("Нулевой максимум признака: max == 0 — деление на ноль")
        return np.asarray(X, dtype=float) / self.max_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class IdentityScaler:
    """«Без нормализации» (x' = x).

    Вариант E карточки — только педагогический контрпример: без нормализации
    «год» (разброс 42) давит «оценку» (разброс ~7), и kNN вырождается в
    «ближайшего по году». Сдавать так нельзя — условие требует нормализацию.
    """

    def fit(self, X: np.ndarray) -> IdentityScaler:
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.transform(X)


SCALERS: dict[str, type] = {
    "minmax": MinMaxScaler,
    "zscore": ZScoreScaler,
    "maxabs": MaxAbsScaler,
    "none": IdentityScaler,
}


def make_scaler(name: str):
    """Создать нормализатор по имени из конфига (minmax | zscore | maxabs | none)."""
    if name not in SCALERS:
        allowed = ", ".join(sorted(SCALERS))
        msg = f"Неизвестная нормализация '{name}'. Доступно: {allowed}"
        raise ValueError(msg)
    return SCALERS[name]()
