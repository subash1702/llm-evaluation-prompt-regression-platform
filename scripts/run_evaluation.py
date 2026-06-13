import argparse, json
from app.db import SessionLocal
from app.services import run_evaluation
p=argparse.ArgumentParser(); p.add_argument("--prompt-name",required=True); p.add_argument("--dataset-name",default="support_qa_v1"); p.add_argument("--dataset-version",type=int)
if __name__=="__main__":
    a=p.parse_args()
    with SessionLocal() as db:
        r=run_evaluation(db,a.prompt_name,a.dataset_name,a.dataset_version); print(json.dumps({"id":str(r.id),"status":r.status,"metrics":r.aggregate_metrics,"regression":r.regression_report},indent=2))
