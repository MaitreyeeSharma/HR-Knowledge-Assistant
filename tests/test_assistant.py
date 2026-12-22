from pathlib import Path
import unittest

from fastapi.testclient import TestClient

from app import app
from hr_assistant.documents import chunk_text, read_documents
from hr_assistant.retrieval import Retriever
from hr_assistant.service import KnowledgeAssistant


class AssistantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.passages = read_documents(Path(__file__).parents[1] / "sample_policies")
        cls.assistant = KnowledgeAssistant(Retriever(cls.passages))

    def test_leave_retrieval(self):
        result = self.assistant.answer("How many days of annual leave accrue?")
        self.assertEqual(result["sources"][0]["document"], "leave.md")
        self.assertIn("20 days", result["answer"])

    def test_recruitment_retrieval(self):
        result = self.assistant.answer("interview feedback scorecard")
        self.assertEqual(result["sources"][0]["document"], "recruitment.md")

    def test_learning_retrieval(self):
        result = self.assistant.answer("professional course reimbursement receipt")
        self.assertEqual(result["sources"][0]["document"], "learning.md")

    def test_unknown_question(self):
        self.assertEqual(self.assistant.answer("quantum neutron wavelength")["mode"], "insufficient_evidence")

    def test_document_filter(self):
        data = self.assistant.answer("annual leave", document="learning.md")
        self.assertFalse(data["sources"])

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            self.assistant.answer(" ")

    def test_chunk_overlap(self):
        self.assertEqual(list(chunk_text("a b c d e", 3, 1)), ["a b c", "c d e"])

    def test_api(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json()["documents"], 3)
            self.assertEqual(client.post("/ask", json={"question": "annual leave"}).status_code, 200)
            self.assertEqual(client.post("/ask", json={"question": "annual leave", "document": "missing.pdf"}).status_code, 404)


if __name__ == "__main__":
    unittest.main()
