import unittest
from app.metrics import aggregate, context_precision, exact_match, faithfulness, percentile, token_f1
class TestMetrics(unittest.TestCase):
    def test_exact(self): self.assertEqual(exact_match("Hello, World!","hello world"),1.0)
    def test_f1_bounded(self): self.assertTrue(0 <= token_f1("refund in 30 days","refund within 30 days") <= 1)
    def test_faithfulness(self): self.assertEqual(faithfulness("refund original method",["refund original method"]),1.0)
    def test_context_precision(self): self.assertEqual(context_precision("refund method",["refund original method","sunny weather"]),0.5)
    def test_percentile(self): self.assertEqual(percentile([1,2,3,4],.5),2.5)
    def test_aggregate(self):
        row={"metrics":{"faithfulness":1,"answer_relevancy":.8,"context_precision":1,"token_f1":.9,"exact_match":1},"latency_ms":10,"input_tokens":100,"output_tokens":20,"estimated_cost_usd":.001}
        result=aggregate([row,row]); self.assertEqual(result["case_count"],2); self.assertEqual(result["total_tokens"],240)
if __name__=="__main__": unittest.main()
