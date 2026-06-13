from app.config import Settings

def detect_regression(current: dict, baseline: dict | None, s: Settings) -> dict:
    reasons, comparisons = [], {}
    for metric, minimum in {"faithfulness": s.min_faithfulness, "answer_relevancy": s.min_answer_relevancy, "context_precision": s.min_context_precision}.items():
        value = float(current.get(metric, 0)); comparisons[f"{metric}_minimum"] = {"current": value, "minimum": minimum}
        if value < minimum: reasons.append(f"{metric}={value:.4f} is below minimum {minimum:.4f}")
    if baseline:
        for metric in ("faithfulness", "answer_relevancy", "context_precision"):
            drop = float(baseline.get(metric, 0)) - float(current.get(metric, 0))
            comparisons[f"{metric}_baseline"] = {"drop": drop}
            if drop > s.regression_max_metric_drop: reasons.append(f"{metric} dropped {drop:.4f}")
        for metric, limit in (("p95_latency_ms", s.regression_max_latency_increase_pct), ("cost_per_1k_tokens_usd", s.regression_max_cost_increase_pct)):
            old, new = float(baseline.get(metric, 0)), float(current.get(metric, 0))
            increase = ((new - old) / old * 100) if old > 0 else 0.0
            comparisons[f"{metric}_baseline"] = {"increase_pct": increase}
            if increase > limit: reasons.append(f"{metric} increased {increase:.2f}%")
    return {"passed": not reasons, "reasons": reasons, "comparisons": comparisons}
