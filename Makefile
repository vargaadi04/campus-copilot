UV ?= uv

.PHONY: sync lint format type test integration real audit evaluate benchmark migrate
sync:
	$(UV) sync --locked --all-extras
lint:
	$(UV) run --locked ruff check .
format:
	$(UV) run --locked ruff format --check .
type:
	$(UV) run --locked mypy src frontend migrations benchmarks scripts
test:
	$(UV) run --locked --all-extras pytest -m "not integration and not real_model"
integration:
	$(UV) run --locked --all-extras pytest -m "integration and not real_model"
real:
	$(UV) run --locked --all-extras pytest -m real_model
audit:
	$(UV) run --locked --all-extras pip-audit --local
migrate:
	$(UV) run --locked alembic upgrade head
evaluate:
	$(UV) run --locked --all-extras campus evaluate --profile smoke --ragas --output .local/evaluation/smoke.json
benchmark:
	$(UV) run --locked --all-extras campus evaluate --profile full --ragas --output .local/evaluation/full.json
