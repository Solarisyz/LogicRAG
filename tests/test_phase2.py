import unittest
from unittest.mock import Mock

from src.evaluation.metrics import answer_scores
from src.models.logic_rag import LogicRAG, parse_plan
from src.retrieval.corpus import CorpusChunk
from src.retrieval.hybrid import SearchHit


class PhaseTwoTests(unittest.TestCase):
    def test_plan_rejects_cycle_and_unknown_parent(self):
        with self.assertRaisesRegex(ValueError, "acyclic"):
            parse_plan({"nodes": [
                {"id": "n1", "question": "First?", "depends_on": ["n2"]},
                {"id": "n2", "question": "Second?", "depends_on": ["n1"]},
            ]})
        with self.assertRaisesRegex(ValueError, "endpoints"):
            parse_plan({"nodes": [
                {"id": "n1", "question": "First?", "depends_on": ["missing"]},
            ]})

    def test_invalid_citation_triggers_supplement_and_binds_child(self):
        client, retriever = Mock(), Mock()
        client.complete.side_effect = [
            ({"nodes": [
                {"id": "n2", "question": "Which river crosses {n1}?", "depends_on": ["n1"]},
                {"id": "n1", "question": "What is the capital of France?", "depends_on": []},
            ]}, "model"),
            ({"status": "sufficient", "answer": "Paris", "evidence": [{"ref": "p1", "quote": "invented"}],
              "summary": "", "missing_fact": "the capital", "followup_query": "France capital Paris"}, "model"),
            ({"status": "sufficient", "answer": "Paris", "evidence": [{"ref": "p1", "quote": "The capital is Paris"}],
              "summary": "France's capital is Paris."}, "model"),
            ({"status": "sufficient", "answer": "Seine", "evidence": [{"ref": "p1", "quote": "The Seine crosses Paris"}],
              "summary": "Paris lies on the Seine."}, "model"),
            ({"status": "sufficient", "evidence": [{"ref": "p3", "quote": "The Seine crosses Paris"}]}, "model"),
            ("Seine", "model"),
        ]
        retriever.search.side_effect = [
            [SearchHit(CorpusChunk("a", "France", "A country in Europe."), 1, 1, 1)],
            [SearchHit(CorpusChunk("b", "France", "The capital is Paris."), 1, 1, 1)],
            [SearchHit(CorpusChunk("c", "Paris", "The Seine crosses Paris."), 1, 1, 1)],
        ]
        result = LogicRAG(client, retriever).answer_question("Which river crosses the capital of France?")
        self.assertEqual([node["id"] for node in result["initial_dag"]], ["n1", "n2"])
        self.assertEqual([step["kind"] for step in result["trace"]], ["node", "supplement", "node"])
        self.assertEqual(result["trace"][0]["evidence_refs"], [])
        self.assertEqual(result["trace"][1]["evidence_refs"][0]["chunk_id"], "b")
        self.assertEqual(result["trace"][2]["query"], "Which river crosses Paris?")
        self.assertEqual(result["full_searches"], 3)
        self.assertEqual(result["answer"], "Seine")
        self.assertEqual(result["stop_reason"], "evidence_sufficient")
        self.assertEqual(result["unresolved_nodes"], [])

    def test_official_answer_normalization_and_f1(self):
        self.assertEqual(answer_scores("The Paris!", "Paris"), {"em": 1.0, "f1": 1.0})
        self.assertEqual(answer_scores("yes indeed", "yes"), {"em": 0.0, "f1": 0.0})
        self.assertEqual(answer_scores("Arc de Triomphe", "Triomphe"), {"em": 0.0, "f1": 0.5})


if __name__ == "__main__":
    unittest.main()
