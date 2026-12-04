# ml-neuroinformatics

Учебный репозиторий курса **«Основы нейроинформатики и машинного обучения»**.

Работа ведётся по DevOps-методологии: каждое задание — отдельная ветка, pull request,
автоматические проверки (CI) и тег с версией. Правила — в [docs/methodology.md](docs/methodology.md).

[![CI](https://github.com/yakirill99/ml-neuroinformatics/actions/workflows/ci.yml/badge.svg)](https://github.com/yakirill99/ml-neuroinformatics/actions/workflows/ci.yml)

## Структура

| Путь | Назначение |
|---|---|
| `src/nnlib/` | Общая библиотека: `data/` — загрузка и предобработка, `models/` — реализации моделей, `training/` — циклы обучения и метрики, `utils/` — утилиты |
| `hwXX_*/` | Папки заданий: условие, ноутбуки, тесты, отчёт |
| `data/` | Датасеты — в git не хранятся, только ссылки на скачивание |
| `configs/` | Гиперпараметры и пути (YAML) |
| `experiments/` | Журнал прогонов: seed, параметры, метрики |
| `docs/` | Методология работы и шаблоны документов |
| `models/` | Артефакты обученных моделей — в git не хранятся |

## Быстрый старт (WSL Ubuntu)

```bash
git clone https://github.com/yakirill99/ml-neuroinformatics.git
cd ml-neuroinformatics

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip

# CPU-сборка PyTorch: ставится быстро; если нужен CUDA — пропусти этот шаг
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[dev]"
pre-commit install
```

Проверка окружения (те же проверки, что и в CI):

```bash
make lint   # ruff + black
make test   # pytest с покрытием
```

Ноутбуки запускаются через `jupyter lab` из активированного окружения.
Перед коммитом вывод ячеек автоматически вычищается хуком `nbstripout`.

## Статус заданий

| № | Задание | Статус | PR | Тег |
|---|---|---|---|---|
| hw01 | [Выбор фильма (kNN)](hw01_movie_knn/README.md) | ✅ принято (вариант A) | [#1](https://github.com/yakirill99/ml-neuroinformatics/pull/1) | v0.1.0 |
| hw02 | [Булева функция (перцептрон)](hw02_boolean_perceptron/README.md) | ✅ принято (вариант A) | [#2](https://github.com/yakirill99/ml-neuroinformatics/pull/2) | v0.2.0 |
| hw03 | [Выдача кредита (перцептрон)](hw03_credit_perceptron/README.md) | ✅ принято (вариант A) | [#3](https://github.com/yakirill99/ml-neuroinformatics/pull/3) | v0.3.0 |

Статусы: ⏳ не начато → 🚧 в работе → 🔍 на ревью → ✅ принято (тег vX.Y.0).
