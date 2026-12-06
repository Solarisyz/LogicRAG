import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src.models.logic_rag import LogicRAG
from src.retrieval.corpus import CorpusChunk, CorpusIndex
from src.retrieval.hybrid import HybridRetriever
from src.utils.llm import InvalidModelResponse

PLAN = [
    {"id": "n1", "question": "What is the capital of France?", "depends_on": []},
    {"id": "n2", "question": "Which river crosses {n1}?", "depends_on": ["n1"]},
]


def sufficient(answer, quote):
    return ({"status": "sufficient", "answer": answer, "evidence": [{"ref": "p1", "quote": quote}]}, "model")


def retriever_for_test():
    chunks = [
        CorpusChunk("a", "France", "The capital of France is Paris. The Seine crosses Paris."),
        *(CorpusChunk(name[0].lower(), name, "A country in Europe.") for name in ("Belgium", "Denmark", "Greece", "Italy", "Spain")),
        CorpusChunk("z", "Zealand", "A Danish island."),
    ]
    index = CorpusIndex(chunks, np.tile(np.array([1, 0], dtype=np.float32), (len(chunks), 1)), Path(), "")
    encoder = Mock()
    encoder.encode.return_value = np.array([[1, 0]], dtype=np.float32)
    return HybridRetriever(index, encoder)


class PhaseThreeTests(unittest.TestCase):
    def test_subset_bm25_reuses_full_corpus_statistics(self):
        retriever = retriever_for_test()
        subset = np.array([0, 1, 6])
        query = "France Zealand"
        np.testing.assert_allclose(retriever.bm25.score(query, subset), retriever.bm25.score(query)[subset])
        hits = retriever.search(query, candidate_rows=[6, 0, 1, 6], top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual({hit.chunk.chunk_id for hit in hits}, {"a", "z"})
        self.assertEqual(retriever.search(query, candidate_rows=[]), [])

    def test_hit_skips_full_search_and_works_at_budget_limit(self):
        client = Mock()
        client.complete.side_effect = [
            sufficient("Paris", "The capital of France is Paris"),
            sufficient("Seine", "The Seine crosses Paris"),
            ("Seine", "model"),
        ]
        retriever = retriever_for_test()
        with patch("src.models.logic_rag.MAX_FULL_SEARCHES", 1):
            result = LogicRAG(client, retriever, cache_enabled=True).answer_question(
                "Which river crosses the capital of France?", initial_dag=PLAN,
            )
        self.assertEqual(result["answer"], "Seine")
        self.assertEqual(result["cache_hits"], 1)
        self.assertEqual(result["full_searches"], 1)
        self.assertEqual(result["llm_calls"], 3)
        self.assertEqual(result["unresolved_nodes"], [])
        self.assertEqual([event["cache_decision"] for event in result["trace"]], ["empty", "hit"])
        hit = result["trace"][1]
        self.assertEqual(hit["query"], "Which river crosses Paris?")
        self.assertEqual(hit["retrieved"], [])
        self.assertEqual(len(hit["cache_candidates"]), 3)
        self.assertEqual(hit["evidence_refs"][0]["chunk_id"], "a")

    def test_misses_fall_back_with_same_embedding_and_archive_repeat_ranks(self):
        failures = [
            ({"status": "insufficient", "answer": "", "evidence": []}, "model"),
            sufficient("Seine", "invented citation"),
            ({"status": "conflicting", "answer": "", "evidence": []}, "model"),
        ]
        reasons = ["insufficient", "invalid_evidence", "conflicting"]
        for cache_output, reason in zip(failures, reasons):
            with self.subTest(reason=reason):
                client = Mock()
                client.complete.side_effect = [
                    sufficient("Paris", "The capital of France is Paris"),
                    cache_output,
                    sufficient("Seine", "The Seine crosses Paris"),
                    ({"status": "sufficient", "evidence": [{"ref": "p1", "quote": "The Seine crosses Paris"}]}, "model"),
                    ("Seine", "model"),
                ]
                retriever = retriever_for_test()
                result = LogicRAG(client, retriever, cache_enabled=True).answer_question(
                    "Which river crosses the capital of France?", initial_dag=PLAN,
                )
                self.assertEqual(result["full_searches"], 2)
                self.assertEqual(result["cache_hits"], 0)
                self.assertEqual(result["llm_calls"], 5)
                self.assertEqual(result["trace"][1]["source"], "full")
                self.assertEqual(result["trace"][1]["cache_reason"], reason)
                self.assertEqual(len(result["trace"][1]["retrieved"]), 6)
                self.assertEqual(retriever.encoder.encode.call_count, 2)
                record = next(record for record in result["recall"] if record["chunk_id"] == "a")
                self.assertEqual(record["first_full_search"], 1)
                self.assertEqual([event["full_search"] for event in record["retrieval_events"]], [1, 2])

    def test_supplement_checks_the_original_node_instead_of_the_search_query(self):
        client = Mock()
        client.complete.side_effect = [
            ({"status": "insufficient", "missing_fact": "the capital", "followup_query": "France capital lookup"}, "model"),
            sufficient("Paris", "The capital of France is Paris"),
            sufficient("Seine", "The Seine crosses Paris"),
            ("Seine", "model"),
        ]
        with patch("src.models.logic_rag.MAX_FULL_SEARCHES", 1):
            result = LogicRAG(client, retriever_for_test(), cache_enabled=True).answer_question(
                "Which river crosses the capital of France?", initial_dag=PLAN,
            )
        self.assertEqual(result["trace"][1]["kind"], "supplement")
        self.assertEqual(result["trace"][1]["query"], "France capital lookup")
        self.assertIn("Current target: What is the capital of France?", client.complete.call_args_list[1].args[0])
        self.assertEqual(result["trace"][2]["query"], "Which river crosses Paris?")
        self.assertEqual(result["full_searches"], 1)
        self.assertEqual(result["cache_hits"], 2)

    def test_invalid_full_json_is_retried_without_repeating_retrieval(self):
        client = Mock()
        client.complete.side_effect = [
            InvalidModelResponse("Bad JSON"),
            sufficient("Paris", "The capital of France is Paris"),
            sufficient("Seine", "The Seine crosses Paris"),
            ({"status": "sufficient", "evidence": [{"ref": "p1", "quote": "The Seine crosses Paris"}]}, "model"),
            ("Seine", "model"),
        ]
        result = LogicRAG(client, retriever_for_test(), cache_enabled=True).answer_question(
            "Which river crosses the capital of France?", initial_dag=PLAN,
        )
        self.assertEqual(result["full_searches"], 1)
        self.assertEqual(result["llm_calls"], 5)
        self.assertIn("complete JSON object", client.complete.call_args_list[1].args[0])


if __name__ == "__main__":
    unittest.main()
