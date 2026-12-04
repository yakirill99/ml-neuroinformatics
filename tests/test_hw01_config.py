"""Тесты загрузки YAML-конфигов и сборки датасета из конфига.

Числа условия задания в тестах не используются: данные живут в
configs/hw01.yaml, здесь — синтетические наборы.
"""

from pathlib import Path

import pytest

from nnlib.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_config_returns_dict(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text("knn:\n  k: 3\n", encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg == {"knn": {"k": 3}}


def test_load_config_rejects_non_dict(tmp_path: Path) -> None:
    cfg_file = tmp_path / "list.yaml"
    cfg_file.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML-словарь"):
        load_config(cfg_file)


def test_load_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_hw01_config_structure() -> None:
    """Структура конфига hw01: какие бы данные ни подставили, ключи стабильны."""
    cfg = load_config(REPO_ROOT / "configs" / "hw01.yaml")
    knn, data = cfg["knn"], cfg["data"]

    assert isinstance(knn["k"], int) and knn["k"] >= 1
    assert knn["metric"] in ("euclidean", "manhattan")
    assert knn["normalization"] in ("minmax", "zscore", "none")
    # условие запрещает сдавать без нормализации; конфиг должен это уважать
    assert knn["normalization"] != "none"

    assert isinstance(data["features"], list) and len(data["features"]) >= 1
    assert isinstance(data["target"], str) and data["target"]
    assert len(data["train"]) >= knn["k"]  # иначе соседей не набрать
    assert len(data["test"]) >= 1

    for row in data["train"]:
        assert set(data["features"]) <= set(row)  # все признаки на месте
        assert data["target"] in row  # и метка тоже
    for row in data["test"]:
        assert set(data["features"]) <= set(row)
