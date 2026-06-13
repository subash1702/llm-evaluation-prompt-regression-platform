import unittest
from app.provider import MockProvider
class TestProvider(unittest.TestCase):
    def test_relevant_sentence(self):
        r=MockProvider().generate("Context: {context}\nQuestion: {question}","How many days for a refund?",["Shipping takes five days.","A refund may be requested within 30 days."],"mock",0)
        self.assertIn("refund",r.answer.lower()); self.assertGreater(r.input_tokens,0)
if __name__=="__main__": unittest.main()
