import unittest
from types import SimpleNamespace
from app.regression import detect_regression
S=SimpleNamespace(min_faithfulness=.7,min_answer_relevancy=.7,min_context_precision=.65,regression_max_metric_drop=.05,regression_max_latency_increase_pct=25,regression_max_cost_increase_pct=20)
class TestRegression(unittest.TestCase):
    def test_pass(self):
        current={"faithfulness":.9,"answer_relevancy":.8,"context_precision":.75,"p95_latency_ms":100,"cost_per_1k_tokens_usd":.01}; self.assertTrue(detect_regression(current,None,S)["passed"])
    def test_metric_drop(self):
        old={"faithfulness":.95,"answer_relevancy":.9,"context_precision":.9,"p95_latency_ms":100,"cost_per_1k_tokens_usd":.01}; new={**old,"faithfulness":.8}; self.assertFalse(detect_regression(new,old,S)["passed"])
    def test_latency(self):
        old={"faithfulness":.9,"answer_relevancy":.9,"context_precision":.9,"p95_latency_ms":100,"cost_per_1k_tokens_usd":.01}; new={**old,"p95_latency_ms":140}; self.assertFalse(detect_regression(new,old,S)["passed"])
if __name__=="__main__": unittest.main()
