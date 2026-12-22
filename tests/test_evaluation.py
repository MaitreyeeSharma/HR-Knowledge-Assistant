import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from app import app
from hr_assistant.documents import read_documents
from hr_assistant.retrieval import Retriever
from hr_assistant.evaluation import evaluate
class EvaluationTests(unittest.TestCase):
    def test_benchmark(self):
        r=evaluate(Retriever(read_documents(Path("sample_policies"))))
        self.assertEqual(r["questions"],7)
        self.assertGreaterEqual(r["recall_at_k"],0.8)
        self.assertEqual(r["abstention_rate"],1)
    def test_interface(self):
        with TestClient(app) as c:
            self.assertIn("Policy search",c.get("/").text)
            self.assertEqual(c.get("/evaluation").status_code,200)
