"""Нейрон с дельта-правилом — собственная реализация на numpy (hw03).

Отличие от правила Розеблатта (nnlib.models.perceptron): активация непрерывная,
а не пороговая, и коррекция происходит на КАЖДОМ предъявлении (градиентный
шаг), а не только при ошибке. Реализованы обе формулы условия практики 3:

  сигмоида: w_i := w_i + η·σ(z)·(1−σ(z))·(y − σ(z))·x_i,
            это градиентный шаг по квадратичной ошибке: σ'(z) = σ·(1−σ);
  ReLU:     w_i := w_i + η·(y − ReLU(z))·x_i, если z ≥ 0;
            вес не меняется, если z < 0 — производная ReLU слева равна нулю.

Здесь z = Σ w_i·x_i, x_0 = 1: порог w0 — вес константного входа и обновляется
тем же правилом. Прогноз: «Да» (1) при a = σ(z) ≥ prediction_threshold,
иначе «Нет» (0); для ReLU прогнозом служит усечённая сумма a = max(0, z).

Политики воспроизводимости (нюансы карточки hw03): примеры предъявляются в
порядке таблицы; число проходов epochs задаётся явно — в условии оно не
определено, формула индексирует примеры k, поэтому в конфиге стоит
минимальное литеральное чтение «один проход» (устойчивость ответа к выбору
числа проходов проверяется разведкой в ноутбуке и run.py); нормализация
признаков выполняется ДО обучения параметрами только обучающей выборки.
"""

from __future__ import annotations

import numpy as np

ACTIVATIONS = ("sigmoid", "relu")


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    """Логистическая активация σ(z) = 1/(1+e^(−z)), численно стабильная.

    Два ветвления эквивалентны математически, но избегают переполнения
    exp при больших |z| (иначе экспонента уходит в inf и даёт NaN).
    """
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def relu(z: np.ndarray | float) -> np.ndarray:
    """ReLU(z) = max(0, z) — усечённая взвешенная сумма."""
    return np.maximum(0.0, np.asarray(z, dtype=float))


class DeltaNeuron:
    """Однослойный нейрон, обучаемый дельта-правилом с заданной активацией.

    Веса хранятся вектором w_ длиной n_features + 1: первый элемент —
    порог w0 (вес константного входа 1), остальные — веса признаков
    в том порядке, в котором колонки поданы в fit. Трассировка history_
    повторяет формат Perceptron из hw02: список по эпохам, каждая запись —
    предъявление одного объекта.
    """

    def __init__(
        self,
        activation: str = "sigmoid",
        eta: float = 0.1,
        w_init: np.ndarray | None = None,
        epochs: int = 1,
    ) -> None:
        if activation not in ACTIVATIONS:
            allowed = ", ".join(ACTIVATIONS)
            msg = f"Неизвестная активация '{activation}'. Доступно: {allowed}"
            raise ValueError(msg)
        if eta <= 0:
            msg = f"eta должна быть > 0, получено {eta}"
            raise ValueError(msg)
        if epochs < 1:
            msg = f"epochs должен быть >= 1, получено {epochs}"
            raise ValueError(msg)
        self.activation = activation
        self.eta = float(eta)
        self.w_init = None if w_init is None else np.asarray(w_init, dtype=float).copy()
        self.epochs = int(epochs)
        self.w_: np.ndarray | None = None
        self.epochs_ = 0
        self.n_updates_ = 0
        self.history_: list[dict] = []

    # --------------------------------------------------------------- внутреннее

    def _augment(self, X: np.ndarray) -> np.ndarray:
        """Дописать слева столбец единиц — вход порога w0 (x_0 = 1 в условии)."""
        X = np.asarray(X, dtype=float)
        return np.hstack([np.ones((len(X), 1)), X])

    def _activate(self, z: float) -> float:
        """Скалярная активация для трассировки по одному предъявлению."""
        if self.activation == "sigmoid":
            return float(sigmoid(np.array([z]))[0])
        return float(relu(np.array([z]))[0])

    def _delta(self, z: float, a: float, target: float, x_aug: np.ndarray) -> np.ndarray:
        """Шаг дельта-правила: приращение всех весов для одного предъявления.

        Сигмоида: η·σ(z)·(1−σ(z))·(y−σ(z))·x — формула условия дословно.
        ReLU при z ≥ 0: η·(y−ReLU(z))·x; при z < 0 производная равна нулю —
        нулевое приращение (веса «замораживаются» на этом предъявлении).
        """
        if self.activation == "sigmoid":
            return self.eta * a * (1.0 - a) * (target - a) * x_aug
        if z >= 0:
            return self.eta * (target - a) * x_aug
        return np.zeros_like(x_aug)

    # --------------------------------------------------------------- открытые

    def fit(self, X: np.ndarray, y: np.ndarray) -> DeltaNeuron:
        """Обучить дельта-правилом ровно epochs проходов; вернуть self.

        Остановки по сходимости нет — непрерывная активация не даёт точного
        нуля ошибки, число проходов является явной политикой (нюанс №2
        карточки). history_ — трассировка «изнутри»: для каждого предъявления
        z, значение активации a, ошибка (y − a), факт обновления и веса
        ПОСЛЕ шага (обновления инкрементальные, как в формуле условия).
        """
        X_aug = self._augment(X)
        y = np.asarray(y, dtype=float)
        if len(X_aug) != len(y):
            msg = f"X и y разной длины: {len(X_aug) - 1} и {len(y)}"  # -1: без столбца единиц
            raise ValueError(msg)
        bad = [t for t in y if t not in (0.0, 1.0)]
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

        w = np.zeros(n_features + 1) if self.w_init is None else self.w_init.copy()

        self.history_ = []
        self.n_updates_ = 0
        for epoch in range(1, self.epochs + 1):
            records: list[dict] = []
            n_updated = 0
            for i, (x_aug, target) in enumerate(zip(X_aug, y, strict=True)):
                z = float(w @ x_aug)
                a = self._activate(z)
                delta = self._delta(z, a, target, x_aug)
                w = w + delta
                updated = bool(np.any(delta != 0.0))
                if updated:
                    n_updated += 1
                    self.n_updates_ += 1
                records.append(
                    {
                        "epoch": epoch,
                        "index": i + 1,  # номер строки выборки, как в условии (с 1)
                        "x": x_aug[1:].copy(),  # признаки без константной единицы
                        "z": z,
                        "a": a,
                        "target": int(target),
                        "error_term": target - a,  # (y − σ(z)) из формулы условия
                        "updated": updated,
                        "w_after": w.copy(),
                    }
                )
            self.history_.append({"epoch": epoch, "records": records, "n_updated": n_updated})

        self.epochs_ = self.epochs
        self.w_ = w
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Значение активации a = σ(z) для каждой строки X (мера «Да»)."""
        if self.w_ is None:
            raise RuntimeError("Модель не обучена: сначала вызовите fit(X, y)")
        z = self._augment(X) @ self.w_
        return (sigmoid if self.activation == "sigmoid" else relu)(z)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Бинарный прогноз: «Да» (1) при a ≥ threshold, иначе «Нет» (0)."""
        if not 0.0 < threshold < 1.0:
            msg = f"threshold должен быть в (0; 1), получено {threshold}"
            raise ValueError(msg)
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> float:
        """Доля верных бинарных прогнозов на X."""
        y = np.asarray(y)
        if len(np.asarray(X, dtype=float)) != len(y):
            msg = f"X и y разной длины: {len(np.asarray(X))} и {len(y)}"
            raise ValueError(msg)
        return float((self.predict(X, threshold) == y).mean())
