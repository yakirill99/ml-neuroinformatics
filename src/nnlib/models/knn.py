"""kNN — метод k ближайших соседей, собственная реализация на numpy.

Механика (вариант A карточки — «увидеть метод изнутри»):
  1. считаем расстояния от тестовой точки до всех обучающих;
  2. берём k ближайших (сортировка стабильная — при равных расстояниях
     порядок как в обучающих данных, результат воспроизводим);
  3. голосование большинством; при ничьей (возможна при чётном k)
     побеждает класс с меньшим номером — правило зафиксировано, чтобы
     результат был детерминированным.
"""

from __future__ import annotations

import numpy as np

METRICS = ("euclidean", "manhattan")


def pairwise_distances(
    X_test: np.ndarray, X_train: np.ndarray, metric: str = "euclidean"
) -> np.ndarray:
    """Матрица расстояний (n_test, n_train) между двумя наборами точек.

    euclidean: sqrt(sum((a - b)^2)), manhattan: sum(|a - b|).
    Данные маленькие (13 объектов), поэтому честная разность по всем парам
    нагляднее векторизованных трюков вроде ||a||^2 + ||b||^2 - 2ab.
    """
    if metric not in METRICS:
        allowed = ", ".join(METRICS)
        msg = f"Неизвестная метрика '{metric}'. Доступно: {allowed}"
        raise ValueError(msg)
    diff = (
        np.asarray(X_test, dtype=float)[:, None, :] - np.asarray(X_train, dtype=float)[None, :, :]
    )
    if metric == "euclidean":
        return np.sqrt((diff**2).sum(axis=2))
    return np.abs(diff).sum(axis=2)


class KNNClassifier:
    """Классификатор k ближайших соседей (модель «ленивая»: обучение —
    это просто запоминание обучающей выборки)."""

    def __init__(self, k: int = 3, metric: str = "euclidean") -> None:
        if k < 1:
            msg = f"k должно быть >= 1, получено {k}"
            raise ValueError(msg)
        if metric not in METRICS:
            allowed = ", ".join(METRICS)
            msg = f"Неизвестная метрика '{metric}'. Доступно: {allowed}"
            raise ValueError(msg)
        self.k = k
        self.metric = metric
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNClassifier:
        """Запомнить обучающую выборку."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if len(X) != len(y):
            msg = f"X и y разной длины: {len(X)} и {len(y)}"
            raise ValueError(msg)
        if self.k > len(X):
            msg = f"k={self.k} больше числа обучающих объектов {len(X)}"
            raise ValueError(msg)
        self.X_train_ = X
        self.y_train_ = y
        return self

    def kneighbors(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Расстояния и индексы k ближайших обучающих объектов для каждой точки.

        Возвращает (distances (n, k), indices (n, k)). Стабильная сортировка
        фиксирует тай-брейки расстояний (нюанс №7 карточки).
        """
        if self.X_train_ is None:
            raise RuntimeError("Модель не обучена: сначала вызовите fit(X, y)")
        distances = pairwise_distances(X, self.X_train_, self.metric)
        order = np.argsort(distances, axis=1, kind="stable")
        return distances[np.arange(len(order))[:, None], order[:, : self.k]], order[:, : self.k]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Прогноз для каждой точки: голосование k ближайших соседей."""
        _, indices = self.kneighbors(X)
        votes = self.y_train_[indices]  # (n_test, k) — классы соседей

        classes = np.unique(self.y_train_)  # отсортированы по возрастанию
        # счётчик голосов: counts[i, c] — сколько соседей проголосовали за класс c
        counts = (votes[:, :, None] == classes[None, None, :]).sum(axis=1)
        # argmax возвращает ПЕРВЫЙ максимум -> при ничьей побеждает меньший класс
        return classes[counts.argmax(axis=1)]
