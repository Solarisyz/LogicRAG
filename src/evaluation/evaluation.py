import json
import time
from pathlib import Path

from config.config import FULL_TOP_K, MAX_FULL_SEARCHES, ROOT
from src.data import load_split
from src.evaluation.metrics import answer_scores
from src.models import direct_qa
from src.utils.files import write_json
from src.utils.llm import ChatClient

def evaluate(
    dataset: str, split: str, variant: str, output: Path | None, limit: int | None,
) -> dict:
    rows = load_split(dataset, split)
    if not rows:
        raise ValueError(f"No questions in {dataset} {split} split.")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive.")
        rows = rows[:limit]

    client = ChatClient.from_environment()
    if variant == "logic-rag":
        from src.models.logic_rag import LogicRAG
        from src.retrieval.corpus import CorpusIndex
        from src.retrieval.hybrid import HybridRetriever
        from src.retrieval.minilm import MiniLM

        encoder = MiniLM()
        corpus = CorpusIndex.load(dataset, encoder)
        rag = LogicRAG(client, HybridRetriever(corpus, encoder))
        answer_question = rag.answer_question
    else:
        def answer_question(question: str) -> dict:
            return direct_qa.answer_question(client, question)

    if output is None:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        output = ROOT / "result" / f"{dataset}-{split}-{variant}-{timestamp}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output.with_suffix(".summary.json")
    scores = []
    failures = 0
    searches = 0
    with output.open("x", encoding="utf-8") as stream:
        for sample in rows:
            started = time.monotonic()
            record = {
                "dataset": dataset,
                "split": split,
                "variant": variant,
                "question_id": sample["id"],
                "question": sample["question"],
                "gold_answer": sample["answer"],
                "provider": client.provider,
                "requested_model": client.model,
            }
            try:
                result = answer_question(sample["question"])
                record.update(result)
                score = answer_scores(result["answer"], sample["answer"])
                scores.append(score)
                searches += result["full_searches"]
                record.update(status="ok", **score)
            except (OSError, ValueError, RuntimeError) as error:
                record.update(status="error", error=str(error))
                failures += 1
            record["duration_seconds"] = round(time.monotonic() - started, 3)
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")
            stream.flush()
            print(f"{dataset} {variant} {sample['id']}: {record['status']}", flush=True)

    summary = {
        "dataset": dataset,
        "split": split,
        "variant": variant,
        "provider": client.provider,
        "requested_model": client.model,
        "total": len(rows),
        "completed": len(scores),
        "failed": failures,
        "em_percent": round(100 * sum(row["em"] for row in scores) / len(rows), 2) if not failures else None,
        "f1_percent": round(100 * sum(row["f1"] for row in scores) / len(rows), 2) if not failures else None,
        "total_full_searches": searches,
        "full_top_k": FULL_TOP_K if variant == "logic-rag" else 0,
        "max_full_searches": MAX_FULL_SEARCHES if variant == "logic-rag" else 0,
        "trace_file": str(output.resolve()),
    }
    write_json(summary_path, summary)
    return summary
