"""Смоук-тесты пакета."""

import nnlib


def test_version() -> None:
    assert nnlib.__version__ == "0.1.0"


def test_subpackages_importable() -> None:
    from nnlib import data, models, training, utils  # noqa: F401
