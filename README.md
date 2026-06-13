# LLM Evaluation and Prompt Regression Platform

Production-style prompt evaluation platform using Python, MLflow, LangSmith, Ragas, Airflow, PostgreSQL, Redis, Docker, FastAPI, and Streamlit.

## Features
- Prompt version registry with one active version per prompt
- Curated Q&A dataset ingestion
- Nightly Airflow regression evaluation
- Faithfulness, answer relevancy, context precision, token-F1, exact match, p95 latency, and normalized cost tracking
- PostgreSQL lineage for prompts, outputs, contexts, metrics, evaluations, and rollbacks
- Redis caching
- MLflow experiment tracking and artifacts
- Optional LangSmith tracing and Ragas evaluation
- Transactional rollback to an earlier prompt version
- Deterministic mock provider for local development without paid APIs
- FastAPI API and Streamlit dashboard

## Quick start

```bash
cp .env.example .env
docker compose up --build
```

Open:
- API docs: http://localhost:8000/docs
- Streamlit: http://localhost:8501
- MLflow: http://localhost:5000
- Airflow: http://localhost:8080 (`admin` / `admin`)

Seed the sample prompt and dataset:

```bash
docker compose exec api python scripts/seed_demo.py
```

Run an evaluation:

```bash
docker compose exec api python scripts/run_evaluation.py --prompt-name support_assistant
```

Rollback:

```bash
docker compose exec api python scripts/rollback_prompt.py \
  --prompt-name support_assistant \
  --target-version 1 \
  --reason "Regression detected"
```

## Local setup

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Start PostgreSQL and Redis, then:

```bash
python scripts/seed_demo.py
uvicorn app.main:app --reload
streamlit run app/dashboard.py
```

## Regression rules

A run fails when an absolute quality threshold is missed, a quality metric drops beyond the configured tolerance, p95 latency rises too much, or normalized token cost rises too much. The baseline is the latest successful run for the same prompt family and dataset.

## Ragas and LangSmith

Set `ENABLE_RAGAS=true` to attempt Ragas metrics. Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` to enable LangSmith traces. The deterministic metrics remain available when external evaluators are disabled.

## Validation

```bash
python -m compileall app scripts airflow tests
python -m unittest discover -s tests -v
docker compose config
```

## Upload to GitHub

Create an empty GitHub repository, then run from this folder:

```bash
git init
git add .
git commit -m "Build LLM evaluation and prompt regression platform"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/llm-evaluation-prompt-regression-platform.git
git push -u origin main
```

Do not commit `.env`; it is excluded by `.gitignore`.

## Resume accuracy note

Only claim 200+ test cases, 12-hour detection, sub-five-minute rollback, production latency, or measured quality gains after reproducing those numbers in your own deployment.
