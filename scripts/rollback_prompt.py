import argparse
from app.db import SessionLocal
from app.services import rollback_prompt
p=argparse.ArgumentParser(); p.add_argument("--prompt-name",required=True); p.add_argument("--target-version",type=int,required=True); p.add_argument("--reason",required=True)
if __name__=="__main__":
    a=p.parse_args()
    with SessionLocal() as db: print("Activated version",rollback_prompt(db,a.prompt_name,a.target_version,a.reason).version)
