.PHONY: compile test up down seed evaluate
compile:
	python -m compileall app scripts airflow tests
test:
	python -m unittest discover -s tests -v
up:
	docker compose up --build
down:
	docker compose down
seed:
	python scripts/seed_demo.py
evaluate:
	python scripts/run_evaluation.py --prompt-name support_assistant
