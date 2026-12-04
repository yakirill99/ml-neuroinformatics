"""Сборка массивов признаков и меток из YAML-конфига задания.

Конфиг описывает данные декларативно: какие поля строк являются признаками,
какое поле — меткой, и сами строки (train/test). Код не знает ни одного
числа условия — он превращает словарь из YAML в numpy-массивы.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _rows_to_matrix(rows: Any, columns: list[str], what: str) -> np.ndarray:
    """Список словарей -> матрица (n_objects, n_features) со значениями float.

    Проверяет на месте типовые ошибки конфига: строка не словарь, пропущено
    поле, значение не число. Bool отдельно запрещён в признаках — это почти
    всегда опечатка (true вместо числа).
    """
    if not isinstance(rows, list) or not rows:
        msg = f"{what}: ожидается непустой список словарей, получено {type(rows).__name__}"
        raise ValueError(msg)

    matrix: list[list[float]] = []
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            msg = f"{what}[{i}]: строка должна быть словарём, получено {type(row).__name__}"
            raise ValueError(msg)
        values: list[float] = []
        for col in columns:
            if col not in row:
                msg = f"{what}[{i}]: нет поля '{col}' (нужны: {', '.join(columns)})"
                raise ValueError(msg)
            value = row[col]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                msg = f"{what}[{i}]['{col}'] = {value!r}: ожидалось число"
                raise ValueError(msg)
            values.append(float(value))
        matrix.append(values)
    return np.array(matrix, dtype=float)


def _rows_to_labels(rows: Any, target: str, what: str) -> np.ndarray:
    """Список словарей -> вектор меток 0/1 из поля target.

    Метка может быть bool (true/false) или числом 0/1; другие значения —
    ошибка конфига, чтобы задача оставалась бинарной.
    """
    labels: list[int] = []
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping) or target not in row:
            msg = f"{what}[{i}]: нет метки '{target}'"
            raise ValueError(msg)
        value = row[target]
        if isinstance(value, bool):
            labels.append(int(value))
        elif value in (0, 1):
            labels.append(int(value))
        else:
            msg = f"{what}[{i}]['{target}'] = {value!r}: ожидалось true/false или 0/1"
            raise ValueError(msg)
    return np.array(labels, dtype=int)


def load_dataset(
    data_cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Блок `data` YAML-конфига -> (X_train, y_train, X_test).

    Ожидаемые ключи:
      - features: имена колонок-признаков (порядок = порядок колонок);
      - target: имя поля-метки (используется только в train);
      - train, test: списки словарей {имя_поля: значение}.
    """
    features = data_cfg.get("features")
    if not isinstance(features, list) or not features:
        msg = "В блоке data не указан непустой список features"
        raise ValueError(msg)
    columns = [str(name) for name in features]

    target = data_cfg.get("target")
    if not isinstance(target, str) or not target:
        msg = "В блоке data не указано имя метки target"
        raise ValueError(msg)

    X_train = _rows_to_matrix(data_cfg.get("train"), columns, "data.train")
    y_train = _rows_to_labels(data_cfg.get("train"), target, "data.train")
    X_test = _rows_to_matrix(data_cfg.get("test"), columns, "data.test")

    return X_train, y_train, X_test
