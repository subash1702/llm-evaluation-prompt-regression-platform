import json, logging, tempfile
from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy import desc, func, select, update
from sqlalchemy.orm import Session, selectinload
import mlflow
from redis import Redis
from app.config import get_settings
from app.db import CaseResult, Dataset, DatasetCase, EvaluationRun, Prompt, PromptVersion, Rollback
from app.metrics import aggregate, answer_relevancy, context_precision, exact_match, faithfulness, token_f1
from app.provider import get_provider
from app.regression import detect_regression

logger = logging.getLogger(__name__); settings = get_settings()

def cache() -> Redis:
    return Redis.from_url(settings.redis_url, decode_responses=True)

def create_prompt_version(db: Session, payload: dict) -> PromptVersion:
    if "{question}" not in payload["template"] or "{context}" not in payload["template"]: raise ValueError("Template requires {question} and {context}")
    prompt = db.scalar(select(Prompt).where(Prompt.name == payload["name"]))
    if not prompt:
        prompt = Prompt(name=payload["name"], description=payload.get("description")); db.add(prompt); db.flush()
    version = db.scalar(select(func.coalesce(func.max(PromptVersion.version),0)+1).where(PromptVersion.prompt_id==prompt.id)) or 1
    if payload.get("activate", True): db.execute(update(PromptVersion).where(PromptVersion.prompt_id==prompt.id).values(is_active=False))
    row = PromptVersion(prompt_id=prompt.id, version=version, template=payload["template"], model_name=payload.get("model_name") or settings.default_model, temperature=payload.get("temperature",0.0), metadata_json=payload.get("metadata",{}), is_active=payload.get("activate",True))
    db.add(row); db.commit(); db.refresh(row)
    try: cache().delete(f"prompt:active:{payload['name']}")
    except Exception: logger.exception("Redis invalidation failed")
    return row

def create_dataset(db: Session, payload: dict) -> Dataset:
    if db.scalar(select(Dataset).where(Dataset.name==payload["name"], Dataset.version==payload.get("version",1))): raise ValueError("Dataset version exists")
    ds = Dataset(name=payload["name"], version=payload.get("version",1), description=payload.get("description"))
    ds.cases = [DatasetCase(external_id=c["external_id"], question=c["question"], reference_answer=c["reference_answer"], contexts=c["contexts"], metadata_json=c.get("metadata",{})) for c in payload["cases"]]
    db.add(ds); db.commit(); db.refresh(ds); return ds

def rollback_prompt(db: Session, name: str, target_version: int, reason: str) -> PromptVersion:
    prompt = db.scalar(select(Prompt).where(Prompt.name==name))
    if not prompt: raise LookupError("Prompt not found")
    current = db.scalar(select(PromptVersion).where(PromptVersion.prompt_id==prompt.id, PromptVersion.is_active.is_(True)))
    target = db.scalar(select(PromptVersion).where(PromptVersion.prompt_id==prompt.id, PromptVersion.version==target_version))
    if not current or not target: raise LookupError("Prompt version not found")
    if current.version == target.version: return target
    try:
        db.execute(update(PromptVersion).where(PromptVersion.prompt_id==prompt.id).values(is_active=False)); target.is_active=True
        db.add(Rollback(prompt_id=prompt.id, from_version=current.version, to_version=target.version, reason=reason)); db.commit(); db.refresh(target)
    except Exception: db.rollback(); raise
    try: cache().delete(f"prompt:active:{name}")
    except Exception: logger.exception("Redis invalidation failed")
    return target

def _ragas(question: str, answer: str, contexts: list[str], reference: str) -> dict | None:
    if not settings.enable_ragas: return None
    try:
        from datasets import Dataset as HFDataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy as ar, context_precision as cp, faithfulness as f
        result = evaluate(HFDataset.from_dict({"question":[question],"answer":[answer],"contexts":[contexts],"ground_truth":[reference]}), metrics=[f,ar,cp], raise_exceptions=False).to_pandas().iloc[0]
        return {"faithfulness":float(result.get("faithfulness",0)),"answer_relevancy":float(result.get("answer_relevancy",0)),"context_precision":float(result.get("context_precision",0))}
    except Exception: logger.exception("Ragas failed; using deterministic metrics"); return None

def run_evaluation(db: Session, prompt_name: str, dataset_name: str, dataset_version: int | None=None) -> EvaluationRun:
    prompt = db.scalar(select(PromptVersion).join(Prompt).where(Prompt.name==prompt_name, PromptVersion.is_active.is_(True)))
    q = select(Dataset).options(selectinload(Dataset.cases)).where(Dataset.name==dataset_name)
    q = q.where(Dataset.version==dataset_version) if dataset_version else q.order_by(desc(Dataset.version)).limit(1)
    dataset = db.scalar(q)
    if not prompt or not dataset: raise LookupError("Active prompt or dataset not found")
    run = EvaluationRun(prompt_version_id=prompt.id,dataset_id=dataset.id,status="running",provider=settings.llm_provider,model_name=prompt.model_name); db.add(run); db.commit(); db.refresh(run)
    provider = get_provider(); rows=[]
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri); mlflow.set_experiment(settings.mlflow_experiment_name)
    try:
        with mlflow.start_run(tags={"prompt_name":prompt_name,"prompt_version":str(prompt.version),"dataset":dataset.name}) as mrun:
            run.mlflow_run_id=mrun.info.run_id; mlflow.log_params({"model":prompt.model_name,"provider":settings.llm_provider,"cases":len(dataset.cases)})
            for case in dataset.cases:
                g=provider.generate(prompt.template,case.question,case.contexts,prompt.model_name,prompt.temperature)
                metrics={"faithfulness":faithfulness(g.answer,case.contexts),"answer_relevancy":answer_relevancy(case.question,g.answer),"context_precision":context_precision(case.question,case.contexts),"token_f1":token_f1(g.answer,case.reference_answer),"exact_match":exact_match(g.answer,case.reference_answer)}
                extra=_ragas(case.question,g.answer,case.contexts,case.reference_answer)
                if extra: metrics.update(extra)
                cost=(g.input_tokens*settings.token_cost_input_per_1m+g.output_tokens*settings.token_cost_output_per_1m)/1_000_000
                row={"dataset_case_id":case.id,"answer":g.answer,"retrieved_contexts":case.contexts,"metrics":metrics,"latency_ms":g.latency_ms,"input_tokens":g.input_tokens,"output_tokens":g.output_tokens,"estimated_cost_usd":cost,"trace_id":g.trace_id}; rows.append(row); db.add(CaseResult(evaluation_run_id=run.id,**row))
            summary=aggregate(rows)
            baseline=db.scalar(select(EvaluationRun).join(PromptVersion,EvaluationRun.prompt_version_id==PromptVersion.id).where(PromptVersion.prompt_id==prompt.prompt_id,EvaluationRun.dataset_id==dataset.id,EvaluationRun.status=="passed",EvaluationRun.prompt_version_id!=prompt.id).order_by(desc(EvaluationRun.completed_at)).limit(1))
            report=detect_regression(summary, baseline.aggregate_metrics if baseline else None, settings)
            run.aggregate_metrics=summary; run.regression_report=report; run.status="passed" if report["passed"] else "failed"; run.completed_at=datetime.now(timezone.utc); db.commit(); db.refresh(run)
            mlflow.log_metrics({k:float(v) for k,v in summary.items() if isinstance(v,(int,float))}); mlflow.log_metric("regression_passed",int(report["passed"]))
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/"summary.json"; p.write_text(json.dumps({"metrics":summary,"regression":report},indent=2)); mlflow.log_artifact(str(p))
            try: cache().setex(f"evaluation:{run.id}",900,json.dumps({"status":run.status,"metrics":summary}))
            except Exception: logger.exception("Redis write failed")
            return run
    except Exception as exc:
        run.status="error"; run.error_message=str(exc); run.completed_at=datetime.now(timezone.utc); db.commit(); raise
