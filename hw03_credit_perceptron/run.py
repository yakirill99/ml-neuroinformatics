"""HW-03 «Выдача кредита» (однослойный перцептрон, дельта-правило): запуск решения.

В коде НЕТ ни одного числа из условия: η, активации, стартовые веса, обучающие
выборки, тестовые точки и политики (нормализация, число проходов, порог
прогноза) читаются из YAML-конфига. Хочешь другую выборку — правь
configs/hw03.yaml, код не меняется.

Вариант A карточки: собственная реализация нейрона в nnlib.models.delta_neuron
с трассировкой каждого предъявления, разведка устойчивости ответа к не заданным
в условии политикам (тип нормализации × число проходов) и две независимые
сверки формул: автоградиент torch (MSE на активации — тот же градиентный шаг,
что в условии, для обеих активаций, включая «заморозку» ReLU при z < 0) и
пересчёт всей трассировки на чистом Python (ReLU — в точной рациональной
арифметике fractions). Бинарный классификатор sklearn для сверки не годится:
его log-loss имеет другой градиент, без множителя σ·(1−σ) (см. отчёт).

Запуск:
    python hw03_credit_perceptron/run.py                     # все варианты
    python hw03_credit_perceptron/run.py --variant page1    # один вариант
    python hw03_credit_perceptron/run.py --config путь/к/другому.yaml
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from nnlib.data.loaders import load_dataset
from nnlib.data.normalization import make_scaler
from nnlib.models.delta_neuron import DeltaNeuron
from nnlib.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "hw03.yaml"

LABELS = {1: "Да", 0: "Нет"}

# сетка разведки устойчивости (нюансы №1–2 карточки: тип нормализации и число
# проходов в условии не заданы — проверяем, меняет ли их выбор ответ на тесте)
ROBUSTNESS_NORMS = ("minmax", "zscore", "maxabs")
ROBUSTNESS_EPOCHS = (1, 2, 3, 5, 10, 20, 50, 100)


def weights_from_config(initial_weights: Any, n_features: int, what: str) -> np.ndarray:
    """Словарь {w0: ..., w1: ..., ...} -> вектор [w0, w1, ..., wn].

    w0 — порог (вес константного входа), wi — вес признака xi (i = 1..n).
    Ключи проверяются: ровно w0 и w1..wn, иначе конфиг не согласован с числом
    признаков.
    """
    if not isinstance(initial_weights, dict):
        msg = f"{what}.initial_weights: ожидается словарь w0..w{n_features}"
        raise ValueError(msg)
    expected = [f"w{i}" for i in range(n_features + 1)]
    missing = [key for key in expected if key not in initial_weights]
    extra = [key for key in initial_weights if key not in expected]
    if missing or extra:
        detail = []
        if missing:
            detail.append(f"нет ключей {missing}")
        if extra:
            detail.append(f"лишние ключи {extra}")
        msg = f"{what}.initial_weights: {', '.join(detail)} (ожидаются {expected})"
        raise ValueError(msg)
    return np.array([float(initial_weights[key]) for key in expected])


def load_variants(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Конфиг hw03 -> словарь {имя варианта: готовые к обучению параметры}."""
    training_cfg = cfg.get("training")
    if not isinstance(training_cfg, dict):
        msg = "В конфиге нет блока training (epochs, prediction_threshold, normalization)"
        raise ValueError(msg)

    variants_cfg = cfg.get("variants")
    if not isinstance(variants_cfg, dict) or not variants_cfg:
        msg = "В конфиге нет блока variants (наборы параметров задания)"
        raise ValueError(msg)

    variants: dict[str, dict[str, Any]] = {}
    for name, vcfg in variants_cfg.items():
        if not isinstance(vcfg, dict):
            msg = f"variants.{name}: ожидается словарь с activation/eta/initial_weights/data"
            raise ValueError(msg)
        X_train, y_train, X_test = load_dataset(vcfg["data"])
        n_features = X_train.shape[1]
        variants[name] = {
            "activation": str(vcfg["activation"]),
            "eta": float(vcfg["eta"]),
            "w_init": weights_from_config(
                vcfg.get("initial_weights"), n_features, f"variants.{name}"
            ),
            "epochs": int(training_cfg["epochs"]),
            "threshold": float(training_cfg["prediction_threshold"]),
            "normalization": str(training_cfg["normalization"]),
            "feature_names": [str(f) for f in vcfg["data"]["features"]],
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
        }
    return variants


def solve_with(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    activation: str,
    eta: float,
    w_init: np.ndarray,
    epochs: int,
    threshold: float,
    normalization: str,
) -> dict[str, Any]:
    """Нормализация по train -> обучение -> прогноз теста (одна конфигурация)."""
    scaler = make_scaler(normalization)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = DeltaNeuron(activation, eta=eta, w_init=w_init, epochs=epochs).fit(
        X_train_scaled, y_train
    )
    return {
        "model": model,
        "history": model.history_,
        "n_updates": model.n_updates_,
        "train_score": model.score(X_train_scaled, y_train, threshold),
        "test_probas": model.predict_proba(X_test_scaled),
        "test_predictions": model.predict(X_test_scaled, threshold),
        "scaler": scaler,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
    }


def solve_variant(variant: dict[str, Any]) -> dict[str, Any]:
    """Решение варианта с политиками из конфига (плюс масштабированные данные)."""
    result = solve_with(
        variant["X_train"],
        variant["y_train"],
        variant["X_test"],
        activation=variant["activation"],
        eta=variant["eta"],
        w_init=variant["w_init"],
        epochs=variant["epochs"],
        threshold=variant["threshold"],
        normalization=variant["normalization"],
    )
    return result


def robustness_grid(variant: dict[str, Any]) -> list[dict[str, Any]]:
    """Ответ на тестовой точке по сетке «нормализация × число проходов».

    Отвечает на вопрос карточки: определяет ли ответ модель с данными η и
    весами при любом разумном дообучении, или он зависит от политик, которых
    в условии нет. Каждая ячейка — полный цикл «нормализация по train ->
    обучение -> прогноз».
    """
    rows: list[dict[str, Any]] = []
    for norm in ROBUSTNESS_NORMS:
        for epochs in ROBUSTNESS_EPOCHS:
            result = solve_with(
                variant["X_train"],
                variant["y_train"],
                variant["X_test"],
                activation=variant["activation"],
                eta=variant["eta"],
                w_init=variant["w_init"],
                epochs=epochs,
                threshold=variant["threshold"],
                normalization=norm,
            )
            rows.append(
                {
                    "нормализация": norm,
                    "проходов": epochs,
                    "a(тест)": float(result["test_probas"][0]),
                    "ответ": int(result["test_predictions"][0]),
                }
            )
    return rows


def torch_cross_check(variant: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Сверка с torch: автоградиент должен воспроизвести формулы условия.

    Формула условия — это градиентный шаг по квадратичной ошибке
    L = (a − y)²/2: dL/dw = σ(z)·(1−σ(z))·(y − σ(z))·x для сигмоиды и
    (y − ReLU(z))·x при z ≥ 0 (а при z < 0 ReLU' = 0 — «заморозка» весов)
    для ReLU. Проверяем, что SGD из torch с той же скоростью обучения,
    стартовыми весами и той же последовательностью примеров приходит к тем
    же весам: градиент считается независимым фреймворком (autograd), а не
    нашей формулой. Бинарный классификатор sklearn не годится для этой
    сверки: SGDClassifier оптимизирует логистическую функцию потерь, чей
    градиент η·(y−σ(z))·x не содержит множителя σ·(1−σ) — траектории
    закономерно не совпадают (это проверено и отражено в отчёте).
    """
    import torch
    import torch.nn as nn

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)

    model = nn.Linear(variant["X_train"].shape[1], 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[variant["w_init"][1], variant["w_init"][2]]]))
        model.bias.copy_(torch.tensor([variant["w_init"][0]]))

    X_t = torch.tensor(result["X_train_scaled"])
    activation = torch.sigmoid if variant["activation"] == "sigmoid" else torch.relu
    optimizer = torch.optim.SGD(model.parameters(), lr=variant["eta"])
    for _ in range(variant["epochs"]):
        for x, target in zip(X_t, variant["y_train"], strict=True):
            optimizer.zero_grad()
            loss = 0.5 * (activation(model(x).squeeze()) - float(target)) ** 2
            loss.backward()
            optimizer.step()

    torch_w = np.concatenate([[model.bias.item()], model.weight.detach().numpy().ravel()])
    our_w = result["model"].w_
    max_diff = float(np.max(np.abs(torch_w - our_w)))
    z_test = float(model(torch.tensor(result["X_test_scaled"][0])).squeeze())
    a_test = (
        1.0 / (1.0 + 2.718281828459045 ** (-z_test))
        if variant["activation"] == "sigmoid"
        else max(0.0, z_test)
    )
    return {
        "torch_weights": torch_w,
        "weights_agree": bool(np.allclose(torch_w, our_w, atol=1e-9)),
        "max_weight_diff": max_diff,
        "z_test": z_test,
        "test_agree": bool((a_test >= variant["threshold"]) == bool(result["test_predictions"][0])),
    }


def independent_trace_check(variant: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Независимый пересчёт всей трассировки обучения вне numpy-кода.

    ReLU — в точной рациональной арифметике (fractions): формулы страницы
    линейно-кусочные, σ(z) = max(0, z) выражается точно, поэтому сверяется
    каждый z и каждый вектор весов после шага. Сигмоида в рациональной
    арифметике невыразима — пересчёт на чистом Python с math.exp, независимый
    от numpy-пути реализации.
    """
    activation = variant["activation"]
    eta = variant["eta"]
    w_init = variant["w_init"]

    use_fractions = activation == "relu"

    def to_num(value: float) -> Any:
        return Fraction(value).limit_denominator(10**12) if use_fractions else float(value)

    def activate(z: Any) -> Any:
        if activation == "relu":
            return max(Fraction(0), z) if use_fractions else max(0.0, z)
        # 1/(1+e^-z) на чистом Python: при больших |z| степень уходит в inf,
        # что даёт корректные 0 или 1 без переполнения (float ** не бросает)
        zz = float(z)
        return 1.0 / (1.0 + 2.718281828459045 ** (-zz))

    w = [to_num(value) for value in w_init]
    eta_num = to_num(eta)
    checked = 0
    max_diff = 0.0
    for epoch_record in result["history"]:
        for record in epoch_record["records"]:
            x_aug = [to_num(1.0)] + [to_num(v) for v in record["x"]]
            z = sum(wi * xi for wi, xi in zip(w, x_aug, strict=True))
            a = activate(z)
            target = to_num(float(record["target"]))
            if activation == "sigmoid":
                w = [
                    wi + eta_num * a * (1 - a) * (target - a) * xi
                    for wi, xi in zip(w, x_aug, strict=True)
                ]
            elif z >= 0:
                w = [wi + eta_num * (target - a) * xi for wi, xi in zip(w, x_aug, strict=True)]
            diff = max(
                abs(float(wi) - float(wj)) for wi, wj in zip(w, record["w_after"], strict=True)
            )
            max_diff = max(max_diff, diff, abs(float(z) - record["z"]))
            checked += 1
    return {
        "arithmetic": "рациональная (fractions)" if use_fractions else "python float",
        "checked": checked,
        "max_diff": max_diff,
        "agree": max_diff < 1e-9,
    }


def _fmt_x(x: np.ndarray, names: list[str]) -> str:
    return ", ".join(f"{name}={value:.6g}" for name, value in zip(names, x, strict=True))


def _fmt_w(w: np.ndarray) -> str:
    return "(" + ", ".join(f"{value:.3f}" for value in w) + ")"


def print_report(
    name: str,
    variant: dict[str, Any],
    result: dict[str, Any],
    grid: list[dict[str, Any]],
    sk: dict[str, Any] | None,
    trace: dict[str, Any],
) -> None:
    """Человекочитаемый разбор: каждый шаг формулы, ответ и его устойчивость."""
    names = variant["feature_names"]
    activation = variant["activation"]
    print(f"\n{'=' * 72}\nHW-03 «Выдача кредита», вариант {name} — {activation}, дельта-правило")
    print(f"{'=' * 72}")
    print(
        f"eta={variant['eta']}, стартовые веса (w0, w1, w2)={_fmt_w(variant['w_init'])}, "
        f"проходов={variant['epochs']}, нормализация={variant['normalization']}, "
        f"порог прогноза={variant['threshold']}"
    )
    scaler = result["scaler"]
    if hasattr(scaler, "min_"):
        print(f"параметры нормализации по train: min={scaler.min_}, max={scaler.max_}")
    elif hasattr(scaler, "mean_"):
        print(f"параметры нормализации по train: mean={scaler.mean_}, std={scaler.std_}")
    elif hasattr(scaler, "max_"):
        print(f"параметры нормализации по train: max={scaler.max_}")

    print("\nШаги обучения (a = σ(z); у ReLU при z < 0 веса заморожены):")
    for epoch in result["history"]:
        for record in epoch["records"]:
            if not record["updated"]:
                continue
            print(
                f"  эпоха {epoch['epoch']}, пример {record['index']} "
                f"({_fmt_x(record['x'], names)}): z={record['z']:.3f}, a={record['a']:.3f}, "
                f"y={record['target']} -> w := {_fmt_w(record['w_after'])}"
            )

    print(
        f"\nИтог: проходов: {variant['epochs']}, обновлений: {result['n_updates']}; "
        f"точность на train: {result['train_score']:.3f}; веса: {_fmt_w(result['model'].w_)}"
    )
    for point, proba, prediction in zip(
        variant["X_test"], result["test_probas"], result["test_predictions"], strict=True
    ):
        print(f"Ответ для ({_fmt_x(point, names)}): a={proba:.3f} -> " f"{LABELS[int(prediction)]}")

    by_norm: dict[str, list[int]] = {}
    for row in grid:
        by_norm.setdefault(row["нормализация"], []).append(row["ответ"])
    stable = all(len(set(answers)) == 1 for answers in by_norm.values())
    print(
        f"\nРазведка устойчивости ({len(grid)} конфигураций: "
        f"{'×'.join(ROBUSTNESS_NORMS)} × проходы {ROBUSTNESS_EPOCHS}): "
        f"ответы по нормализациям: "
        + "; ".join(f"{norm}: {sorted(set(a))}" for norm, a in by_norm.items())
        + (" — ответ устойчив" if stable else " — ответ ЗАВИСИТ от политик!")
    )
    if not stable:
        for row in grid:
            mark = "*" if row["проходов"] in (1, 2, 3) else ""
            print(
                f"    {row['нормализация']:7s} проходов={row['проходов']:>3}: "
                f"a={row['a(тест)']:.3f} -> {LABELS[row['ответ']]}{mark}"
            )

    if sk is not None:
        print(
            f"\nСверка с torch (автоградиент MSE на активации, те же η и стартовые веса): веса "
            f"{'СОВПАЛИ' if sk['weights_agree'] else 'РАЗОШЛИСЬ'} "
            f"(макс. разница {sk['max_weight_diff']:.2e}); z(тест) в torch = {sk['z_test']:.3f}, "
            f"прогноз {'СОВПАЛ' if sk['test_agree'] else 'РАЗОШЁЛСЯ'}"
        )
    print(
        f"Независимый пересчёт трассировки ({trace['arithmetic']}): "
        f"{trace['checked']} предъявлений, макс. расхождение {trace['max_diff']:.2e} — "
        f"{'формулы воспроизведены верно' if trace['agree'] else 'РАСХОЖДЕНИЕ!'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HW-03: перцептрон «Выдача кредита» из YAML-конфига"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="путь к YAML-конфигу (по умолчанию configs/hw03.yaml)",
    )
    parser.add_argument("--variant", help="имя одного варианта из конфига (по умолчанию — все)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    variants = load_variants(cfg)
    if args.variant is not None:
        if args.variant not in variants:
            known = ", ".join(variants)
            msg = f"Нет варианта '{args.variant}' в конфиге. Доступны: {known}"
            raise SystemExit(msg)
        variants = {args.variant: variants[args.variant]}

    for name, variant in variants.items():
        result = solve_variant(variant)
        grid = robustness_grid(variant)
        torch_check = torch_cross_check(variant, result)
        trace = independent_trace_check(variant, result)
        print_report(name, variant, result, grid, torch_check, trace)


if __name__ == "__main__":
    main()
