from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "LLM Evaluation and Prompt Regression Platform"
    database_url: str = "postgresql+psycopg://prompt_eval:prompt_eval@localhost:5432/prompt_eval"
    redis_url: str = "redis://localhost:6379/0"
    llm_provider: Literal["mock", "openai"] = "mock"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    default_model: str = "gpt-4.1-mini"
    default_temperature: float = 0.0
    token_cost_input_per_1m: float = 0.40
    token_cost_output_per_1m: float = 1.60
    enable_ragas: bool = False
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "prompt-regression-platform"
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "prompt-regression"
    min_faithfulness: float = 0.70
    min_answer_relevancy: float = 0.70
    min_context_precision: float = 0.65
    regression_max_metric_drop: float = 0.05
    regression_max_latency_increase_pct: float = 25.0
    regression_max_cost_increase_pct: float = 20.0
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

@lru_cache
def get_settings() -> Settings:
    return Settings()
