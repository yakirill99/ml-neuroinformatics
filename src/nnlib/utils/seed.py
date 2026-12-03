"""Воспроизводимость: единая установка seed во всех генераторах случайности."""

import os
import random

import numpy as np

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Зафиксировать seed для random, numpy и (если установлен) torch.

    Вызывается в начале каждого эксперимента, чтобы прогон можно было
    повторить с тем же результатом. PYTHONHASHSEED влияет на хэши строк
    и словарей; смена переменной действует на новые процессы.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        # torch ставится опционально; задания на numpy работают без него
        pass
