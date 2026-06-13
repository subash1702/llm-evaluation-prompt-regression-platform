import re, time
from dataclasses import dataclass
from openai import OpenAI
from app.config import get_settings

@dataclass(frozen=True)
class Generation:
    answer: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    trace_id: str | None = None

def estimate_tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.3))

class MockProvider:
    def generate(self, template: str, question: str, contexts: list[str], model: str, temperature: float) -> Generation:
        del model, temperature
        start = time.perf_counter(); context = "\n".join(contexts)
        rendered = template.format(context=context, question=question)
        q = {x.lower() for x in re.findall(r"\w+", question) if len(x) > 2}
        sentences = re.split(r"(?<=[.!?])\s+", context.strip())
        scored = [(len(q & {x.lower() for x in re.findall(r"\w+", s)}), s) for s in sentences]
        score, answer = max(scored, default=(0, "The supplied context does not contain an answer."))
        if score == 0: answer = "The supplied context does not contain an answer."
        return Generation(answer, estimate_tokens(rendered), estimate_tokens(answer), (time.perf_counter()-start)*1000)

class OpenAIProvider:
    def __init__(self) -> None:
        s = get_settings()
        if not s.openai_api_key: raise ValueError("OPENAI_API_KEY is required")
        kwargs = {"api_key": s.openai_api_key}
        if s.openai_base_url: kwargs["base_url"] = s.openai_base_url
        self.client = OpenAI(**kwargs)
    def generate(self, template: str, question: str, contexts: list[str], model: str, temperature: float) -> Generation:
        prompt = template.format(context="\n\n".join(contexts), question=question); start = time.perf_counter()
        response = self.client.responses.create(model=model, input=prompt, temperature=temperature)
        usage = getattr(response, "usage", None); answer = response.output_text.strip()
        return Generation(answer, int(getattr(usage,"input_tokens",estimate_tokens(prompt))), int(getattr(usage,"output_tokens",estimate_tokens(answer))), (time.perf_counter()-start)*1000, getattr(response,"id",None))

def get_provider():
    return OpenAIProvider() if get_settings().llm_provider == "openai" else MockProvider()
