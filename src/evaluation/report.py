import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from config.config import (
    BM25_B, BM25_K1, CACHE_TOP_J, DATA_REVISION, DATASETS, DENSE_WEIGHT,
    EMBEDDING_MODEL, EMBEDDING_REVISION, EVALUATION_SIZE, FULL_TOP_K,
    MAX_FULL_SEARCHES, SAMPLE_SEED, SPARSE_WEIGHT,
)
from src.data import dataset_paths, load_split
from src.evaluation.metrics import answer_scores
from src.models.logic_rag import parse_plan
from src.retrieval.corpus import read_corpus
from src.utils.files import atomic_file, sha256, write_json

METHODS = ("direct-qa", "logic-rag", "cache-rag")
LABELS = {"hotpotqa": "HotpotQA", "2wikimultihopqa": "2WikiMultiHopQA"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def completed_trace(
    directory: Path, dataset: str, method: str, *, split: str = "evaluation", size: int = EVALUATION_SIZE,
) -> Path:
    prefix = f"{dataset}-{method}"
    paths = sorted(directory.glob(f"{prefix}*.summary.json"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for path in paths:
        value = json.loads(path.read_text(encoding="utf-8"))
        if (
            value.get("dataset") == dataset and value.get("variant") == method
            and value.get("split") == split and value.get("total") == size
            and value.get("completed") == size and value.get("failed") == 0
        ):
            trace = path.with_name(path.name.removesuffix(".summary.json") + ".jsonl")
            require(trace.is_file(), f"Missing completed trace file: {trace}.")
            return trace
    raise ValueError(f"No complete run for {dataset}/{method} in {directory}.")


def audit_rag(record: dict, corpus: dict[str, str], cached: bool, event_counts: Counter) -> None:
    question_id = record["question_id"]
    node_ids = {node.id for node in parse_plan({"nodes": record["initial_dag"]})}
    require(record["cache_enabled"] == cached and record["initial_dag_replayed"] == cached,
            f"Incorrect cache or plan mode for {question_id}.")
    resolved = set()
    occurrences = defaultdict(list)
    searches = 0
    decisions = Counter()
    step_ids = set()

    for step in record["trace"]:
        require(step["step_id"] not in step_ids and set(step["depends_on"]) <= resolved,
                f"Repeated step or unresolved dependency for {question_id}.")
        step_ids.add(step["step_id"])
        decision, source = step["cache_decision"], step["source"]
        decisions[decision] += 1
        candidate_ids = {hit["chunk_id"] for hit in step["cache_candidates"]}
        require(len(candidate_ids) == len(step["cache_candidates"]) <= CACHE_TOP_J
                and candidate_ids <= occurrences.keys(), f"Invalid cache candidates for {question_id}.")
        if cached:
            require(decision in {"empty", "hit", "miss"}, f"Invalid cache decision for {question_id}.")
            if decision == "empty":
                require(not occurrences and not candidate_ids, f"Nonempty recall for cache-empty {question_id}.")
            else:
                require(bool(candidate_ids), f"Cache lookup returned no candidates for {question_id}.")
            if decision == "hit":
                require(source == "cache" and bool(step["evidence_refs"]), f"Unsupported cache hit for {question_id}.")
            else:
                require(source in {"full", "budget"}, f"Cache miss did not fall back for {question_id}.")
        else:
            require(decision == "disabled" and source == "full", f"Cache state in disabled run for {question_id}.")

        hits = step["retrieved"]
        if source == "full":
            searches += 1
            require(len(hits) == FULL_TOP_K, f"Incorrect full Top-k for {question_id}.")
            for rank, hit in enumerate(hits, 1):
                chunk_id = hit["chunk_id"]
                require(hit["rank"] == rank and chunk_id in corpus, f"Invalid full hit for {question_id}.")
                occurrences[chunk_id].append({
                    "full_search": searches, "step_id": step["step_id"], "node_id": step["node_id"], "rank": rank,
                })
        else:
            require(not hits, f"Non-full step returned full hits for {question_id}.")
        if source == "budget":
            require(searches == MAX_FULL_SEARCHES and step["status"] == "budget_exhausted",
                    f"Incorrect exhausted-budget step for {question_id}.")
        require(step["full_searches"] == searches, f"Inconsistent cumulative searches for {question_id}.")

        allowed = candidate_ids if source == "cache" else occurrences.keys()
        for evidence in step["evidence_refs"]:
            chunk_id = evidence["chunk_id"]
            quote = " ".join(evidence["quote"].split())
            require(chunk_id in allowed and bool(quote) and quote in corpus[chunk_id],
                    f"Invalid evidence citation for {question_id}.")
        node_id = step["node_id"]
        if node_id:
            require(node_id in node_ids, f"Unknown DAG node for {question_id}.")
            if step["status"] == "sufficient":
                resolved.add(node_id)

    require(searches == record["full_searches"] <= MAX_FULL_SEARCHES, f"Invalid search budget for {question_id}.")
    require(set(record["unresolved_nodes"]) == node_ids - resolved, f"Incorrect unresolved nodes for {question_id}.")
    require(record["cache_hits"] == decisions["hit"] and
            record["cache_lookups"] == sum(decisions[key] for key in ("empty", "hit", "miss")),
            f"Invalid cache counters for {question_id}.")
    recall = record["recall"]
    require(len(recall) == len(occurrences) and
            {item["chunk_id"]: item["retrieval_events"] for item in recall} == occurrences,
            f"Incorrect recall history for {question_id}.")
    for item in recall:
        require(item["first_full_search"] == item["retrieval_events"][0]["full_search"],
                f"Incorrect initial recall for {question_id}.")
    event_counts.update(decisions)


def audit_batch(
    path: Path, dataset: str, method: str, samples: list[dict], corpus: dict[str, str], *, split: str = "evaluation",
) -> tuple[dict, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {row["question_id"]: row for row in rows}
    require(len(rows) == len(by_id) == len(samples) and by_id.keys() == {row["id"] for row in samples},
            f"{path} does not contain exactly the frozen question IDs.")
    events = Counter()
    for sample in samples:
        row = by_id[sample["id"]]
        require(
            row["dataset"] == dataset and row["split"] == split and row["variant"] == method
            and row["status"] == "ok" and row["question"] == sample["question"] and row["gold_answer"] == sample["answer"],
            f"Mismatched result record for {sample['id']} in {path}.",
        )
        require(answer_scores(row["answer"], sample["answer"]) == {"em": row["em"], "f1": row["f1"]},
                f"Answer metrics do not match for {sample['id']} in {path}.")
        if method == "direct-qa":
            require(row["full_searches"] == 0 and not row["trace"] and not row["initial_dag"],
                    f"Direct QA used retrieval for {sample['id']}.")
        else:
            audit_rag(row, corpus, method == "cache-rag", events)
    identities = {
        (row["provider"], row["requested_model"], tuple(row["response_models"])) for row in rows
    }
    require(len(identities) == 1, f"Model configuration varied within {path}.")
    provider, model, response_models = identities.pop()
    require(bool(response_models), f"Missing response model in {path}.")
    stats = {
        "file": path.name, "sha256": sha256(path), "questions": len(rows),
        "provider": provider, "requested_model": model, "response_models": list(response_models),
        "em_percent": round(100 * mean(row["em"] for row in rows), 2),
        "f1_percent": round(100 * mean(row["f1"] for row in rows), 2),
        "full_searches": sum(row["full_searches"] for row in rows),
        "full_supplements": sum(
            step["kind"] == "supplement" and step["source"] == "full"
            for row in rows for step in row["trace"]
        ),
        "cache_decisions": dict(events) if method == "cache-rag" else {},
        "llm_calls": sum(row["llm_calls"] for row in rows),
        "mean_duration_seconds": round(mean(row["duration_seconds"] for row in rows), 3),
    }
    return by_id, stats


def report_markdown(report: dict) -> str:
    config = report["config"]
    lines = [
        "# LogicRAG 阶段 4 正式实验",
        "",
        f"两个数据集各 {config['questions_per_dataset']} 题。模型为 `{config['requested_model']}`。"
        f"全库 Top-{config['full_top_k']}，缓存 Top-{config['cache_top_j']}，"
        f"每题至多 {config['max_full_searches']} 次全库检索。",
        "",
        "## 实验一 · 答案 EM / token F1（%）",
        "",
        "| 数据集 | 无检索 QA | 无缓存 LogicRAG | 缓存版 LogicRAG |",
        "|---|---:|---:|---:|",
    ]
    for result in report["datasets"]:
        metrics = result["methods"]
        columns = " | ".join(
            f"{metrics[method]['em_percent']:.2f} / {metrics[method]['f1_percent']:.2f}" for method in METHODS
        )
        lines.append(f"| {LABELS[result['dataset']]} | {columns} |")
    lines += [
        "",
        "## 实验二 · 同一初始 DAG 下的全库检索次数",
        "",
        "| 数据集 | 关闭总次数 | 开启总次数 | 净节省 | 每题平均节省 | 节省比例 | 少查 / 相同 / 多查 | 缓存命中 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in report["datasets"]:
        comparison = result["comparison"]
        lines.append(
            f"| {LABELS[result['dataset']]} | {comparison['full_off']} | {comparison['full_on']} | "
            f"{comparison['saved_total']} | {comparison['saved_per_question']:.2f} | "
            f"{comparison['saved_percent']:.2f}% | {comparison['fewer']} / {comparison['equal']} / "
            f"{comparison['more']} | {comparison['hits']} |"
        )
    lines += [
        "",
        f"两套数据合计全库检索从 {report['totals']['full_off']} 次变为 "
        f"{report['totals']['full_on']} 次，净节省 {report['totals']['saved']} 次"
        f"（{report['totals']['saved_percent']:.2f}%）。",
        "",
        "净节省按每题关闭次数减开启次数计算。缓存命中跳过当前全库检索，后续新增或取消的补查也影响整题次数。",
        "",
        "## 诊断数据",
        "",
        "| 数据集 | 全库补查 · 关 / 开 | LLM 调用数 · 关 / 开 | 平均整题耗时（秒）· 关 / 开 | 缓存为空 / 未命中 |",
        "|---|---:|---:|---:|---:|",
    ]
    for result in report["datasets"]:
        base = result["methods"]["logic-rag"]
        cache = result["methods"]["cache-rag"]
        decisions = cache["cache_decisions"]
        lines.append(
            f"| {LABELS[result['dataset']]} | {base['full_supplements']} / {cache['full_supplements']} | "
            f"{base['llm_calls']} / {cache['llm_calls']} | "
            f"{base['mean_duration_seconds']:.2f} / {cache['mean_duration_seconds']:.2f} | "
            f"{decisions.get('empty', 0)} / {decisions.get('miss', 0)} |"
        )
    lines += [
        "",
        "无缓存组的模型调用与耗时包含初始建图，缓存组复用该图。耗时也受并发与 API 波动影响。",
        "",
        "[逐题配对和运行文件索引](summary.json) · [冻结配置](frozen-config.json)",
    ]
    return "\n".join(lines) + "\n"


def make_report(directory: Path) -> dict:
    datasets = []
    configurations = set()
    frozen_data = {}
    for dataset in DATASETS:
        samples = load_split(dataset, "evaluation")
        require(len(samples) == EVALUATION_SIZE, f"Incorrect sample size for {dataset}.")
        _, corpus_path, manifest_path = dataset_paths(dataset)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        require(manifest["files"][corpus_path.name] == sha256(corpus_path),
                f"Corpus has changed since sampling: {corpus_path}.")
        frozen_data[dataset] = {
            "sample_manifest": f"dataset/splits/{dataset}.json",
            "manifest_sha256": sha256(manifest_path),
            "files": manifest["files"],
            "question_ids": [sample["id"] for sample in samples],
        }
        corpus = {chunk.chunk_id: " ".join(chunk.search_text.split()) for chunk in read_corpus(corpus_path)}
        audited = {
            method: audit_batch(completed_trace(directory, dataset, method), dataset, method, samples, corpus)
            for method in METHODS
        }
        methods = {method: batch[1] for method, batch in audited.items()}
        configurations.update(
            (stats["provider"], stats["requested_model"], tuple(stats["response_models"])) for stats in methods.values()
        )
        baseline, cache = audited["logic-rag"][0], audited["cache-rag"][0]
        pairs = []
        for sample in samples:
            key = sample["id"]
            off, on = baseline[key], cache[key]
            require(off["initial_dag"] == on["initial_dag"], f"Initial DAG differs for {key}.")
            pairs.append({
                "question_id": key, "full_off": off["full_searches"], "full_on": on["full_searches"],
                "saved": off["full_searches"] - on["full_searches"], "cache_hits": on["cache_hits"],
            })
        saved = sum(row["saved"] for row in pairs)
        full_off, full_on = (methods[mode]["full_searches"] for mode in ("logic-rag", "cache-rag"))
        comparison = {
            "full_off": full_off, "full_on": full_on, "saved_total": saved,
            "saved_per_question": mean(row["saved"] for row in pairs),
            "saved_percent": 100 * saved / full_off,
            "fewer": sum(row["saved"] > 0 for row in pairs),
            "equal": sum(row["saved"] == 0 for row in pairs),
            "more": sum(row["saved"] < 0 for row in pairs),
            "hits": sum(row["cache_hits"] for row in pairs),
        }
        datasets.append({"dataset": dataset, "methods": methods, "comparison": comparison, "pairs": pairs})
    require(len(configurations) == 1, "Methods used different provider or model configurations.")
    provider, model, response_models = configurations.pop()
    config = {
        "provider": provider, "requested_model": model, "response_models": list(response_models),
        "temperature": 0, "thinking": False, "source_revision": DATA_REVISION, "seed": SAMPLE_SEED,
        "questions_per_dataset": EVALUATION_SIZE, "datasets": frozen_data,
        "embedding_model": EMBEDDING_MODEL, "embedding_revision": EMBEDDING_REVISION,
        "full_top_k": FULL_TOP_K, "cache_top_j": CACHE_TOP_J, "max_full_searches": MAX_FULL_SEARCHES,
        "bm25_k1": BM25_K1, "bm25_b": BM25_B, "sparse_weight": SPARSE_WEIGHT, "dense_weight": DENSE_WEIGHT,
    }
    full_off = sum(result["comparison"]["full_off"] for result in datasets)
    full_on = sum(result["comparison"]["full_on"] for result in datasets)
    saved = full_off - full_on
    totals = {
        "full_off": full_off, "full_on": full_on, "saved": saved,
        "saved_percent": 100 * saved / full_off,
    }
    report = {"config": config, "datasets": datasets, "totals": totals}
    write_json(directory / "frozen-config.json", config)
    write_json(directory / "summary.json", report)
    with atomic_file(directory / "REPORT.md") as temporary:
        temporary.write_text(report_markdown(report), encoding="utf-8")
    return report
