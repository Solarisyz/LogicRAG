import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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


def read_completed(path: Path, rows: list[dict], context: dict, plans: dict) -> dict[str, dict]:
    requested = {row["id"]: row for row in rows}
    completed = {}
    seen = set()
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break  # A process interrupted during a write can leave its last row incomplete.
            raise
        if not isinstance(record, dict):
            raise ValueError(f"Invalid result object in {path}.")
        question_id = record.get("question_id")
        sample = requested.get(question_id) if isinstance(question_id, str) else None
        if (
            not sample or question_id in seen or any(record.get(key) != value for key, value in context.items())
            or record.get("question") != sample["question"] or record.get("gold_answer") != sample["answer"]
            or record.get("initial_dag_replayed") != (question_id in plans)
            or record.get("status") not in {"ok", "error"}
        ):
            raise ValueError(f"Result does not match the requested run in {path} (question {question_id}).")
        seen.add(question_id)
        if record["status"] == "ok":
            if question_id in plans and record.get("initial_dag") != plans[question_id]:
                raise ValueError(f"Replay plan changed for {question_id} in {path}.")
            completed[question_id] = record
    return completed


def evaluate(
    dataset: str, split: str, variant: str, output: Path | None, limit: int | None,
    *, cache_enabled: bool = False, reuse_plans: Path | None = None, workers: int = 1,
    resume_from: Path | None = None,
) -> dict:
    if variant != "logic-rag" and (cache_enabled or reuse_plans is not None):
        raise ValueError("Cache and plan replay require --variant logic-rag.")
    if workers < 1:
        raise ValueError("--workers must be positive.")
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
    context = {
        "dataset": dataset, "split": split, "variant": run_variant,
        "provider": client.provider, "requested_model": client.model,
    }
    prior = read_completed(resume_from, rows, context, plans) if resume_from is not None else {}
    pending = [sample for sample in rows if sample["id"] not in prior]

    def run_sample(sample: dict) -> dict:
        started = time.monotonic()
        record = {
            **context,
            "question_id": sample["id"],
            "question": sample["question"],
            "gold_answer": sample["answer"],
            "initial_dag_replayed": sample["id"] in plans,
        }
        try:
            if variant == "logic-rag":
                result = rag.answer_question(sample["question"], initial_dag=plans.get(sample["id"]))
            else:
                result = direct_qa.answer_question(client, sample["question"])
            record.update(result, status="ok", **answer_scores(result["answer"], sample["answer"]))
        except (OSError, ValueError, RuntimeError) as error:
            record.update(status="error", error=str(error))
        record["duration_seconds"] = round(time.monotonic() - started, 3)
        return record

    records = []
    with output.open("x", encoding="utf-8") as stream:
        def save(record: dict) -> None:
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")
            stream.flush()

        for record in prior.values():
            save(record)
        if workers == 1:
            for record in map(run_sample, pending):
                save(record)
                print(f"{dataset} {run_variant} {record['question_id']}: {record['status']}", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for future in as_completed([pool.submit(run_sample, sample) for sample in pending]):
                    record = future.result()
                    save(record)
                    print(f"{dataset} {run_variant} {record['question_id']}: {record['status']}", flush=True)

    scores = [record for record in records if record["status"] == "ok"]
    failures = len(records) - len(scores)
    summary = {
        **context,
        "total": len(rows),
        "completed": len(scores),
        "failed": failures,
        "em_percent": round(100 * sum(row["em"] for row in scores) / len(rows), 2) if not failures else None,
        "f1_percent": round(100 * sum(row["f1"] for row in scores) / len(rows), 2) if not failures else None,
        "total_full_searches": sum(row["full_searches"] for row in scores),
        "cache_enabled": cache_enabled,
        "total_cache_lookups": sum(row.get("cache_lookups", 0) for row in scores),
        "total_cache_hits": sum(row.get("cache_hits", 0) for row in scores),
        "total_llm_calls": sum(row["llm_calls"] for row in scores),
        "reuse_plans": str(reuse_plans.resolve()) if reuse_plans is not None else None,
        "workers": workers,
        "resumed_questions": len(prior),
        "full_top_k": FULL_TOP_K if variant == "logic-rag" else 0,
        "max_full_searches": MAX_FULL_SEARCHES if variant == "logic-rag" else 0,
        "trace_file": str(output.resolve()),
    }
    write_json(summary_path, summary)
    return summary
