from typing import Any
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import desc, select
from sqlalchemy.orm import Session
from app.config import get_settings
from app.db import Base, EvaluationRun, Prompt, PromptVersion, engine, get_db
from app.services import create_dataset, create_prompt_version, rollback_prompt, run_evaluation

class PromptIn(BaseModel):
    name: str
    template: str
    description: str | None = None
    model_name: str | None = None
    temperature: float = Field(default=0.0, ge=0, le=2)
    metadata: dict[str, Any] = Field(default_factory=dict)
    activate: bool = True
    @field_validator("template")
    @classmethod
    def placeholders(cls, value: str) -> str:
        if "{context}" not in value or "{question}" not in value: raise ValueError("Template requires {context} and {question}")
        return value

class DatasetIn(BaseModel):
    name: str
    version: int = 1
    description: str | None = None
    cases: list[dict[str, Any]]

class EvalIn(BaseModel):
    prompt_name: str
    dataset_name: str
    dataset_version: int | None = None

class RollbackIn(BaseModel):
    target_version: int
    reason: str

settings=get_settings(); app=FastAPI(title=settings.app_name,version="0.1.0")

@app.on_event("startup")
def startup() -> None:
    Base.metadata.create_all(engine)

@app.get("/")
def root() -> dict[str,str]: return {"name":settings.app_name,"docs":"/docs"}

@app.get("/api/v1/health")
def health() -> dict[str,str]: return {"status":"ok"}

@app.post("/api/v1/prompts")
def add_prompt(payload: PromptIn, db: Session=Depends(get_db)):
    try:
        row=create_prompt_version(db,payload.model_dump()); return {"id":row.id,"version":row.version,"active":row.is_active}
    except Exception as exc: raise HTTPException(400,str(exc)) from exc

@app.get("/api/v1/prompts")
def prompts(db: Session=Depends(get_db)):
    return [{"id":p.id,"name":p.name,"description":p.description} for p in db.scalars(select(Prompt).order_by(Prompt.name))]

@app.get("/api/v1/prompts/{name}/versions")
def versions(name: str, db: Session=Depends(get_db)):
    rows=db.scalars(select(PromptVersion).join(Prompt).where(Prompt.name==name).order_by(desc(PromptVersion.version)))
    return [{"id":r.id,"version":r.version,"model":r.model_name,"active":r.is_active,"created_at":r.created_at} for r in rows]

@app.post("/api/v1/datasets")
def add_dataset(payload: DatasetIn, db: Session=Depends(get_db)):
    try:
        ds=create_dataset(db,payload.model_dump()); return {"id":ds.id,"name":ds.name,"version":ds.version,"cases":len(ds.cases)}
    except Exception as exc: raise HTTPException(400,str(exc)) from exc

@app.post("/api/v1/evaluations/run")
def evaluate(payload: EvalIn, db: Session=Depends(get_db)):
    try:
        run=run_evaluation(db,payload.prompt_name,payload.dataset_name,payload.dataset_version)
        return {"id":str(run.id),"status":run.status,"aggregate_metrics":run.aggregate_metrics,"regression_report":run.regression_report,"mlflow_run_id":run.mlflow_run_id}
    except LookupError as exc: raise HTTPException(404,str(exc)) from exc
    except Exception as exc: raise HTTPException(500,str(exc)) from exc

@app.get("/api/v1/evaluations")
def evaluations(limit: int=50, db: Session=Depends(get_db)):
    rows=db.scalars(select(EvaluationRun).order_by(desc(EvaluationRun.started_at)).limit(min(max(limit,1),500)))
    return [{"id":str(r.id),"status":r.status,"model_name":r.model_name,"aggregate_metrics":r.aggregate_metrics,"regression_report":r.regression_report,"started_at":r.started_at} for r in rows]

@app.post("/api/v1/prompts/{name}/rollback")
def rollback(name: str,payload: RollbackIn,db: Session=Depends(get_db)):
    try:
        row=rollback_prompt(db,name,payload.target_version,payload.reason); return {"version":row.version,"active":row.is_active}
    except LookupError as exc: raise HTTPException(404,str(exc)) from exc
