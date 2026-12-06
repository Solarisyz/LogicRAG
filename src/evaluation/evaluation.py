import json
import time
from pathlib import Path

from config.config import FULL_TOP_K, MAX_FULL_SEARCHES, ROOT
from src.data import load_split
from src.evaluation.metrics import answer_scores
from src.models import direct_qa
from src.utils.files import write_json
from src.utils.llm import ChatClient

def read_plans(path: Path, dataset: str, split: str, samples: list[dict]) -> dict[str, list[dict]]:
    requested = {sample["id"]: sample["question"] for sample in samples}
    plans = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"Expected a result object in {path}.")
        question_id = record.get("question_id")
        if not isinstance(question_id, str) or question_id not in requested:
            continue
        dag = record.get("initial_dag")
        if (
            question_id in plans or record.get("dataset") != dataset or record.get("split") != split
            or record.get("question") != requested[question_id]
            or record.get("status") != "ok" or not isinstance(dag, list) or not dag
        ):
            raise ValueError(f"Invalid or duplicate replay plan for {question_id} in {path}.")
        plans[question_id] = dag
    if requested.keys() - plans.keys():
        raise ValueError(f"{path} lacks plans for {len(requested.keys() - plans.keys())} selected questions.")
    return plans


def evaluate(
    dataset: str, split: str, variant: str, output: Path | None, limit: int | None,
    *, cache_enabled: bool = False, reuse_plans: Path | None = None,
) -> dict:
    if variant != "logic-rag" and (cache_enabled or reuse_plans is not None):
        raise ValueError("Cache and plan replay require --variant logic-rag.")
    rows = load_split(dataset, split)
    if not rows:
        raise ValueError(f"No questions in {dataset} {split} split.")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive.")
        rows = rows[:limit]

    plans = read_plans(reuse_plans, dataset, split, rows) if reuse_plans is not None else {}
    client = ChatClient.from_environment()
    if variant == "logic-rag":
        from src.models.logic_rag import LogicRAG
        from src.retrieval.corpus import CorpusIndex
        from src.retrieval.hybrid import HybridRetriever
        from src.retrieval.minilm import MiniLM

        encoder = MiniLM()
        corpus = CorpusIndex.load(dataset, encoder)
        rag = LogicRAG(client, HybridRetriever(corpus, encoder), cache_enabled=cache_enabled)

    run_variant = "cache-rag" if cache_enabled else variant
    if output is None:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        output = ROOT / "result" / f"{dataset}-{split}-{run_variant}-{timestamp}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output.with_suffix(".summary.json")
    scores = []
    failures = 0
    searches = 0
    cache_lookups = 0
    cache_hits = 0
    llm_calls = 0
    with output.open("x", encoding="utf-8") as stream:
        for sample in rows:
            started = time.monotonic()
            record = {
                "dataset": dataset,
                "split": split,
                "variant": run_variant,
                "question_id": sample["id"],
                "question": sample["question"],
                "gold_answer": sample["answer"],
                "provider": client.provider,
                "requested_model": client.model,
                "initial_dag_replayed": sample["id"] in plans,
            }
            try:
                if variant == "logic-rag":
                    result = rag.answer_question(sample["question"], initial_dag=plans.get(sample["id"]))
                else:
                    result = direct_qa.answer_question(client, sample["question"])
                record.update(result)
                score = answer_scores(result["answer"], sample["answer"])
                scores.append(score)
                searches += result["full_searches"]
                cache_lookups += result.get("cache_lookups", 0)
                cache_hits += result.get("cache_hits", 0)
                llm_calls += result["llm_calls"]
                record.update(status="ok", **score)
            except (OSError, ValueError, RuntimeError) as error:
                record.update(status="error", error=str(error))
                failures += 1
            record["duration_seconds"] = round(time.monotonic() - started, 3)
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")
            stream.flush()
            print(f"{dataset} {run_variant} {sample['id']}: {record['status']}", flush=True)

    summary = {
        "dataset": dataset,
        "split": split,
        "variant": run_variant,
        "provider": client.provider,
        "requested_model": client.model,
        "total": len(rows),
        "completed": len(scores),
        "failed": failures,
        "em_percent": round(100 * sum(row["em"] for row in scores) / len(rows), 2) if not failures else None,
        "f1_percent": round(100 * sum(row["f1"] for row in scores) / len(rows), 2) if not failures else None,
        "total_full_searches": searches,
        "cache_enabled": cache_enabled,
        "total_cache_lookups": cache_lookups,
        "total_cache_hits": cache_hits,
        "total_llm_calls": llm_calls,
        "reuse_plans": str(reuse_plans.resolve()) if reuse_plans is not None else None,
        "full_top_k": FULL_TOP_K if variant == "logic-rag" else 0,
        "max_full_searches": MAX_FULL_SEARCHES if variant == "logic-rag" else 0,
        "trace_file": str(output.resolve()),
    }
    write_json(summary_path, summary)
    return summary
