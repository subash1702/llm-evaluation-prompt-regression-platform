import json
from pathlib import Path
from sqlalchemy import select
from app.db import Base, Dataset, Prompt, SessionLocal, engine
from app.services import create_dataset, create_prompt_version
ROOT=Path(__file__).resolve().parents[1]
def main() -> None:
    Base.metadata.create_all(engine)
    prompt=json.loads((ROOT/"data/sample_prompt.json").read_text()); dataset=json.loads((ROOT/"data/sample_dataset.json").read_text())
    with SessionLocal() as db:
        if not db.scalar(select(Prompt).where(Prompt.name==prompt["name"])): print("Prompt version",create_prompt_version(db,prompt).version,"created")
        else: print("Prompt already exists")
        if not db.scalar(select(Dataset).where(Dataset.name==dataset["name"],Dataset.version==dataset["version"])): print("Dataset",create_dataset(db,dataset).name,"created")
        else: print("Dataset already exists")
if __name__=="__main__": main()
