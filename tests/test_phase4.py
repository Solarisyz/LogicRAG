import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.evaluation import read_completed
from src.evaluation.report import audit_rag


class PhaseFourTests(unittest.TestCase):
    def test_resume_keeps_successes_retries_errors_and_checks_initial_plan(self):
        plan = [{"id": "n1", "question": "Where?", "depends_on": []}]
        samples = [
            {"id": "a", "question": "Where?", "answer": "Paris"},
            {"id": "b", "question": "Who?", "answer": "A person"},
        ]
        context = {"dataset": "hotpotqa", "variant": "cache-rag", "provider": "qwen"}
        records = [
            {**context, "question_id": sample["id"], "question": sample["question"],
             "gold_answer": sample["answer"], "initial_dag_replayed": True,
             "initial_dag": plan, "status": status}
            for sample, status in zip(samples, ("ok", "error"))
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "previous.jsonl"
            path.write_text("\n".join(map(json.dumps, records)) + '\n{"truncated"', encoding="utf-8")
            self.assertEqual(set(read_completed(path, samples, context, {"a": plan, "b": plan})), {"a"})
            with self.assertRaisesRegex(ValueError, "Replay plan changed"):
                read_completed(path, samples, context, {"a": [{"id": "changed"}], "b": plan})

    def test_audit_rejects_cache_candidates_that_were_never_recalled(self):
        record = {
            "question_id": "a", "cache_enabled": True, "initial_dag_replayed": True,
            "initial_dag": [{"id": "n1", "question": "Where?", "depends_on": []}],
            "trace": [{
                "step_id": "step-1", "depends_on": [], "cache_decision": "hit", "source": "cache",
                "cache_candidates": [{"chunk_id": "unseen"}],
            }],
        }
        with self.assertRaisesRegex(ValueError, "Invalid cache candidates"):
            audit_rag(record, {"unseen": "An unrelated passage."}, True, {})
