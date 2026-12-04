"""Однослойный перцептрон Розеблатта — собственная реализация на numpy.

Механика (вариант A карточки hw02 — «увидеть обучение изнутри»):
  1. прогноз нейрона: y = step(z), где z = w0 + w1*x1 + ... + wn*xn;
     активация step(z) = 1 при z >= 0 и 0 при z < 0 — редкий случай z = 0
     задаётся параметром threshold_at_zero, чтобы результат был
     воспроизводимым (нюанс №3 карточки);
  2. правило Розеблатта: вес меняется ТОЛЬКО при ошибке —
     w += eta * (t - y) * x, включая порог w0: это вес константного
     входа 1, поэтому w0 += eta * (t - y) (нюансы №1–2 карточки;
     это не SGD: при верном прогнозе ничего не происходит);
  3. эпохи проходят по выборке в исходном порядке (нюанс №4 карточки);
     обучение останавливается на первой эпохе без ошибок — для линейно
     разделимой выборки такая обязательно наступит (теорема сходимости
     перцептрона), а лимит epochs_max служит диагностикой неразделимости.
"""

from __future__ import annotations

import numpy as np


def step(z: np.ndarray | float, threshold_at_zero: int = 1) -> np.ndarray:
    """Пороговая активация: 1 при z > 0, 0 при z < 0, policy при z = 0.

    threshold_at_zero — зафиксированная политика для граничного случая
    z = 0 (1 или 0): без неё два «одинаковых» прогона могли бы разойтись.
    """
    if threshold_at_zero not in (0, 1):
        msg = f"threshold_at_zero должен быть 0 или 1, получено {threshold_at_zero}"
        raise ValueError(msg)
    z = np.asarray(z, dtype=float)
    out = (z > 0).astype(int)
    if threshold_at_zero == 1:
        out = out | (z == 0).astype(int)
    return out


class Perceptron:
    """Однослойный перцептрон: линейная гиперплоскость + порог.

    Веса хранятся вектором w_ длиной n_features + 1: первый элемент —
    порог w0 (вес константного входа 1), остальные — веса признаков
    в том порядке, в котором колонки поданы в fit.
    """

    def __init__(
        self,
        eta: float = 1.0,
        w_init: np.ndarray | None = None,
        epochs_max: int = 100,
        threshold_at_zero: int = 1,
    ) -> None:
        if eta <= 0:
            msg = f"eta должна быть > 0, получено {eta}"
            raise ValueError(msg)
        if epochs_max < 1:
            msg = f"epochs_max должен быть >= 1, получено {epochs_max}"
            raise ValueError(msg)
        if threshold_at_zero not in (0, 1):
            msg = f"threshold_at_zero должен быть 0 или 1, получено {threshold_at_zero}"
            raise ValueError(msg)
        self.eta = float(eta)
        self.w_init = None if w_init is None else np.asarray(w_init, dtype=float).copy()
        self.epochs_max = int(epochs_max)
        self.threshold_at_zero = int(threshold_at_zero)
        self.w_: np.ndarray | None = None
        self.converged_: bool = False
        self.epochs_ = 0
        self.n_updates_ = 0
        self.history_: list[dict] = []

    # --------------------------------------------------------------- внутреннее

    def _augment(self, X: np.ndarray) -> np.ndarray:
        """Дописать слева столбец единиц — вход порога w0."""
        X = np.asarray(X, dtype=float)
        return np.hstack([np.ones((len(X), 1)), X])

    def _net(self, w: np.ndarray, x_aug: np.ndarray) -> float:
        """Взвешенная сумма z = w0*1 + w1*x1 + ... + wn*xn для одного объекта."""
        return float(w @ x_aug)

    # --------------------------------------------------------------- открытые

    def fit(self, X: np.ndarray, y: np.ndarray) -> Perceptron:
        """Обучить по правилу Розеблатта; вернуть self.

        history_ — трассировка «изнутри»: список по эпохам, каждая запись —
        предъявление одного объекта с z, прогнозом, меткой, фактом ошибки и
        весами ПОСЛЕ шага (обновления происходят сразу, инкрементально).
        """
        X_aug = self._augment(X)
        y = np.asarray(y)
        if len(X_aug) != len(y):
            msg = f"X и y разной длины: {len(X_aug) - 1} и {len(y)}"  # -1: без столбца единиц
            raise ValueError(msg)
        bad = [t for t in y if t not in (0, 1)]
        if bad:
            msg = f"метки должны быть 0/1, получено: {bad[:3]}"
            raise ValueError(msg)

        n_features = X_aug.shape[1] - 1
        if self.w_init is not None and len(self.w_init) != n_features + 1:
            msg = (
                f"w_init длиной {len(self.w_init)} не соответствует "
                f"{n_features} признакам (нужно {n_features + 1}: w0 и веса признаков)"
            )
            raise ValueError(msg)

        # стартовые веса: из w_init, иначе нулевые; при zero-старте и политике
        # step(0)=1 первый объект с меткой 0 сразу даст ошибку — обучение начнётся
        w = np.zeros(n_features + 1) if self.w_init is None else self.w_init.copy()

        self.history_ = []
        self.n_updates_ = 0
        self.converged_ = False
        n_errors = -1  # войти в цикл первой эпохи
        epoch = 0
        while not self.converged_ and epoch < self.epochs_max and n_errors != 0:
            epoch += 1
            n_errors = 0
            records: list[dict] = []
            for i, (x_aug, target) in enumerate(zip(X_aug, y, strict=True)):
                z = self._net(w, x_aug)
                predicted = int(step(z, self.threshold_at_zero))
                if predicted != target:
                    # правило Розеблатта: корректируем ВСЕ веса, включая w0
                    # (вес константного входа 1)
                    w = w + self.eta * (target - predicted) * x_aug
                    n_errors += 1
                    self.n_updates_ += 1
                records.append(
                    {
                        "epoch": epoch,
                        "index": i + 1,  # номер строки выборки, как в условии (с 1)
                        "x": x_aug[1:].copy(),  # признаки без константной единицы
                        "z": z,
                        "predicted": predicted,
                        "target": int(target),
                        "error": bool(predicted != target),
                        "w_after": w.copy(),
                    }
                )
            self.history_.append({"epoch": epoch, "records": records, "n_errors": n_errors})
            self.converged_ = n_errors == 0

        self.epochs_ = epoch
        self.w_ = w
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Прогноз класса (0/1) для каждой строки X."""
        if self.w_ is None:
            raise RuntimeError("Модель не обучена: сначала вызовите fit(X, y)")
        return step(self._augment(X) @ self.w_, self.threshold_at_zero)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Доля верных прогнозов на X — мера сходимости обучения."""
        y = np.asarray(y)
        if len(np.asarray(X, dtype=float)) != len(y):
            msg = f"X и y разной длины: {len(np.asarray(X))} и {len(y)}"
            raise ValueError(msg)
        return float((self.predict(X) == y).mean())
