"""Тесты собственной реализации kNN, сборки датасета из YAML и leave-one-out.

Каждый тест объясняет, какое поведение метода он фиксирует — это часть
«разобраться изнутри» (вариант A карточки).
"""

import numpy as np
import pytest

from nnlib.data.loaders import load_dataset
from nnlib.models.knn import KNNClassifier, pairwise_distances
from nnlib.training.validation import leave_one_out_accuracy, leave_one_out_predict

# ---------------------------------------------------------------- расстояния


def test_pairwise_distances_matches_numpy_reference() -> None:
    rng = np.random.default_rng(7)
    points_a, points_b = rng.uniform(size=(4, 3)), rng.uniform(size=(6, 3))
    expected = np.linalg.norm(points_a[:, None, :] - points_b[None, :, :], axis=2)
    np.testing.assert_allclose(pairwise_distances(points_a, points_b, "euclidean"), expected)


def test_pairwise_distances_manhattan() -> None:
    points_a = np.array([[0.0, 0.0]])
    points_b = np.array([[3.0, 4.0]])
    assert pairwise_distances(points_a, points_b, "manhattan")[0, 0] == 7.0


def test_pairwise_distances_unknown_metric_raises() -> None:
    with pytest.raises(ValueError, match="Неизвестная метрика"):
        pairwise_distances(np.zeros((1, 2)), np.zeros((1, 2)), "cosine")


# ---------------------------------------------------------------- kNN


def test_knn_majority_vote_of_three() -> None:
    X = np.array([[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]])
    y = np.array([1, 1, 0, 0, 0, 0])
    model = KNNClassifier(k=3).fit(X, y)
    # точка у «нулевой» группы: соседи 0.0, 0.1, 0.2 -> голоса 1,1,0 -> класс 1
    assert model.predict([[0.05]])[0] == 1
    # точка у «десятерной» группы: соседи 10.0, 10.1, 10.2 -> голоса 0,0,0
    assert model.predict([[9.9]])[0] == 0


def test_knn_stable_tie_break_keeps_train_order() -> None:
    """Два соседа на равном расстоянии: победа за тем, кто раньше в train."""
    X = np.array([[0.0], [1.0]])
    y = np.array([1, 0])
    model = KNNClassifier(k=1).fit(X, y)
    # точка 0.5 равноудалена от обоих; стабильная сортировка выбирает индекс 0
    assert model.predict([[0.5]])[0] == 1
    _, indices = model.kneighbors([[0.5]])
    assert indices[0, 0] == 0


def test_knn_even_k_tie_break_chooses_smaller_class() -> None:
    """Чётное k: ничья 1-1 разрешается в пользу меньшего номера класса."""
    X = np.array([[0.0], [1.0]])
    y = np.array([1, 0])
    model = KNNClassifier(k=2).fit(X, y)
    assert model.predict([[0.5]])[0] == 0


def test_knn_kneighbors_sorted_by_distance() -> None:
    X = np.array([[0.0], [5.0], [1.0], [3.0]])
    y = np.array([0, 1, 0, 1])
    model = KNNClassifier(k=3).fit(X, y)
    distances, indices = model.kneighbors([[1.1]])
    assert list(indices[0]) == [2, 0, 3]  # d=0.1, 1.1, 1.9 — по возрастанию
    assert list(distances[0]) == pytest.approx([0.1, 1.1, 1.9])


def test_knn_validation_errors() -> None:
    X, y = np.array([[0.0], [1.0]]), np.array([0, 1])
    with pytest.raises(ValueError, match="k должно быть"):
        KNNClassifier(k=0)
    with pytest.raises(ValueError, match="Неизвестная метрика"):
        KNNClassifier(k=1, metric="chebyshev")
    with pytest.raises(ValueError, match="разной длины"):
        KNNClassifier(k=1).fit(X, np.array([0]))
    with pytest.raises(ValueError, match="больше числа обучающих"):
        KNNClassifier(k=5).fit(X, y)
    with pytest.raises(RuntimeError, match="не обучена"):
        KNNClassifier(k=1).predict([[0.0]])


# ------------------------------------------------------- данные из YAML


def _dataset_cfg() -> dict:
    return {
        "features": ["score", "age"],
        "target": "win",
        "train": [
            {"score": 1.5, "age": 10, "win": True},
            {"score": 2.5, "age": 20, "win": False},
        ],
        "test": [{"score": 3.0, "age": 30}],
    }


def test_load_dataset_builds_arrays() -> None:
    X_train, y_train, X_test = load_dataset(_dataset_cfg())
    np.testing.assert_allclose(X_train, [[1.5, 10.0], [2.5, 20.0]])
    np.testing.assert_array_equal(y_train, [1, 0])
    np.testing.assert_allclose(X_test, [[3.0, 30.0]])


def test_load_dataset_accepts_zero_one_labels() -> None:
    cfg = _dataset_cfg()
    cfg["train"][0]["win"] = 1
    _, y_train, _ = load_dataset(cfg)
    np.testing.assert_array_equal(y_train, [1, 0])


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda c: c.update(features=[]), "features"),
        (lambda c: c.update(target=""), "target"),
        (lambda c: c["train"][0].pop("score"), "score"),
        (lambda c: c["train"][0].update(score=True), "число"),
        (lambda c: c["train"][0].update(score="9.8"), "число"),
        (lambda c: c["train"][0].update(win="да"), "true/false"),
        (lambda c: c["train"][0].update(win=2), "true/false"),
        (lambda c: c["test"][0].pop("age"), "age"),
    ],
)
def test_load_dataset_config_errors_are_clear(mutate, match: str) -> None:
    cfg = _dataset_cfg()
    mutate(cfg)
    with pytest.raises(ValueError, match=match):
        load_dataset(cfg)


# ---------------------------------------------------------------- LOO


def test_leave_one_out_on_separable_data_is_perfect() -> None:
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    y = np.array([0, 0, 1, 1])
    factory = lambda: KNNClassifier(k=1)  # noqa: E731 — краткая фабрика для теста
    preds = leave_one_out_predict(factory, X, y)
    np.testing.assert_array_equal(preds, y)
    assert leave_one_out_accuracy(factory, X, y) == 1.0


def test_leave_one_out_retrains_each_fold() -> None:
    """LOO должен исключать объект i из обучения: иначе он «видит» сам себя."""
    # один объект без пары: k=1, при исключении самого себя его не угадать
    X = np.array([[0.0], [1.0], [100.0]])
    y = np.array([0, 0, 1])
    factory = lambda: KNNClassifier(k=1)  # noqa: E731
    preds = leave_one_out_predict(factory, X, y)
    assert preds[2] == 0  # сосед — только класс 0, точность заведомо не 100%
    assert leave_one_out_accuracy(factory, X, y) == pytest.approx(2 / 3)
