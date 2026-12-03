.PHONY: setup hooks lint format test train report clean

setup:            ## создать .venv и установить всё нужное
	python3 -m venv .venv
	.venv/bin/pip install -U pip
	.venv/bin/pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
	.venv/bin/pip install -e ".[dev]"
	$(MAKE) hooks

hooks:            ## включить pre-commit хуки
	.venv/bin/pre-commit install

lint:             ## те же проверки, что в CI
	.venv/bin/ruff check .
	.venv/bin/black --check .

format:           ## автоисправление стиля
	.venv/bin/ruff check --fix .
	.venv/bin/black .

test:             ## тесты с покрытием
	.venv/bin/pytest -v --cov=nnlib --cov-report=term-missing

train:            ## обучение: make train HW=hw01
	@echo "make train HW=$(HW): появится вместе с первым заданием"

report:           ## сборка отчёта: make report HW=hw01
	@echo "make report HW=$(HW): появится вместе с первым заданием"

clean:            ## удалить кэши
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
