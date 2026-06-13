import os
from datetime import datetime, timedelta
import httpx
from airflow.decorators import dag, task
API=os.getenv("AIRFLOW_API_BASE_URL","http://api:8000"); DATASET=os.getenv("AIRFLOW_DATASET_NAME","support_qa_v1"); PROMPTS=[p.strip() for p in os.getenv("AIRFLOW_PROMPT_NAMES","support_assistant").split(",") if p.strip()]
@dag(dag_id="nightly_prompt_regression",schedule="0 0 * * *",start_date=datetime(2025,1,1),catchup=False,default_args={"owner":"ml-platform","retries":2,"retry_delay":timedelta(minutes=5)},tags=["llm","evaluation"])
def nightly():
    @task
    def evaluate(prompt_name: str) -> dict:
        r=httpx.post(f"{API}/api/v1/evaluations/run",json={"prompt_name":prompt_name,"dataset_name":DATASET},timeout=3600); r.raise_for_status(); result=r.json()
        if result["status"]!="passed": raise RuntimeError(f"Regression for {prompt_name}: {result.get('regression_report',{}).get('reasons',[])}")
        return {"prompt":prompt_name,"run_id":result["id"]}
    for name in PROMPTS: evaluate.override(task_id=f"evaluate_{name}")(name)
nightly()
