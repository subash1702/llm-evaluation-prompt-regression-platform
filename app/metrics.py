import math, re
from collections import Counter

def normalize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())

def token_f1(prediction: str, reference: str) -> float:
    p, r = Counter(normalize(prediction)), Counter(normalize(reference))
    overlap = sum((p & r).values())
    if not overlap: return 0.0
    precision, recall = overlap / max(1, sum(p.values())), overlap / max(1, sum(r.values()))
    return 2 * precision * recall / (precision + recall)

def exact_match(prediction: str, reference: str) -> float:
    return float(normalize(prediction) == normalize(reference))

def faithfulness(answer: str, contexts: list[str]) -> float:
    a, c = set(normalize(answer)), set(normalize(" ".join(contexts)))
    return len(a & c) / len(a) if a else 0.0

def answer_relevancy(question: str, answer: str) -> float:
    q, a = set(normalize(question)), set(normalize(answer))
    return min(1.0, len(q & a) / max(1, min(len(q), 6))) if q and a else 0.0

def context_precision(question: str, contexts: list[str]) -> float:
    q = set(normalize(question))
    return sum(bool(q & set(normalize(c))) for c in contexts) / len(contexts) if contexts else 0.0

def percentile(values: list[float], p: float) -> float:
    if not values: return 0.0
    ordered = sorted(values); rank = (len(ordered) - 1) * p
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)

def aggregate(rows: list[dict]) -> dict:
    if not rows: raise ValueError("Cannot aggregate empty results")
    n = len(rows); tokens = sum(r["input_tokens"] + r["output_tokens"] for r in rows)
    cost = sum(r["estimated_cost_usd"] for r in rows)
    avg = lambda key: sum(r["metrics"][key] for r in rows) / n
    return {
        "faithfulness": round(avg("faithfulness"), 6),
        "answer_relevancy": round(avg("answer_relevancy"), 6),
        "context_precision": round(avg("context_precision"), 6),
        "token_f1": round(avg("token_f1"), 6),
        "exact_match": round(avg("exact_match"), 6),
        "p50_latency_ms": round(percentile([r["latency_ms"] for r in rows], .5), 3),
        "p95_latency_ms": round(percentile([r["latency_ms"] for r in rows], .95), 3),
        "total_cost_usd": round(cost, 8),
        "cost_per_1k_tokens_usd": round(cost / tokens * 1000, 8) if tokens else 0.0,
        "total_tokens": tokens,
        "case_count": n,
    }
