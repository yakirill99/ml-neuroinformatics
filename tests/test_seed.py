"""Тесты воспроизводимости seed."""

import random

import numpy as np
import pytest

from nnlib.utils import DEFAULT_SEED, set_seed


def test_default_seed_value() -> None:
    assert DEFAULT_SEED == 42


def test_numpy_reproducible() -> None:
    set_seed(123)
    a = np.random.rand(10)
    set_seed(123)
    b = np.random.rand(10)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_series() -> None:
    set_seed(1)
    a = np.random.rand(10)
    set_seed(2)
    b = np.random.rand(10)
    assert not np.array_equal(a, b)


def test_python_random_reproducible() -> None:
    set_seed(7)
    a = [random.random() for _ in range(10)]
    set_seed(7)
    b = [random.random() for _ in range(10)]
    assert a == b


@pytest.mark.parametrize("seed", [0, 42, 2026])
def test_accepts_any_seed(seed: int) -> None:
    set_seed(seed)  # не должно падать


def test_torch_seed_if_installed() -> None:
    torch = pytest.importorskip("torch")
    set_seed(11)
    a = torch.rand(5)
    set_seed(11)
    b = torch.rand(5)
    assert torch.equal(a, b)
