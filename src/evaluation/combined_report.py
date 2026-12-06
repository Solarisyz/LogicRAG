import json
from pathlib import Path
from statistics import mean

from config.config import (
    BM25_B, BM25_K1, CACHE_TOP_J, DATA_REVISION, DATASETS, DENSE_WEIGHT,
    EMBEDDING_MODEL, EMBEDDING_REVISION, EVALUATION_SIZE, EXTENSION_SIZE, FULL_TOP_K,
    MAX_FULL_SEARCHES, SPARSE_WEIGHT,
)
from src.data import dataset_paths, extension_path, load_split
from src.evaluation.report import LABELS, audit_batch, completed_trace, require
from src.retrieval.corpus import read_corpus
from src.utils.files import atomic_file, sha256, write_json

METHODS = ("logic-rag", "cache-rag")


def aggregate(label: str, records: dict[str, list[dict]]) -> dict:
    methods = {
        method: {
            "em_percent": round(100 * mean(row["em"] for row in rows), 2),
            "f1_percent": round(100 * mean(row["f1"] for row in rows), 2),
            "full_searches": sum(row["full_searches"] for row in rows),
        }
        for method, rows in records.items()
    }
    full_off, full_on = (methods[method]["full_searches"] for method in METHODS)
    saved = full_off - full_on
    return {
        "dataset": label, "questions": len(records["logic-rag"]), "methods": methods,
        "searches_saved": saved, "searches_saved_percent": round(100 * saved / full_off, 2) if full_off else None,
    }


def make_combined_report(original_dir: Path, extension_dir: Path) -> Path:
    require(original_dir.resolve() != extension_dir.resolve(), "Use separate directories for the two runs.")
    original_summary = json.loads((original_dir / "summary.json").read_text(encoding="utf-8"))
    frozen = original_summary["config"]
    original_runs = {result["dataset"]: result["methods"] for result in original_summary["datasets"]}
    current_settings = {
        "source_revision": DATA_REVISION,
        "embedding_model": EMBEDDING_MODEL, "embedding_revision": EMBEDDING_REVISION,
        "full_top_k": FULL_TOP_K, "cache_top_j": CACHE_TOP_J, "max_full_searches": MAX_FULL_SEARCHES,
        "bm25_k1": BM25_K1, "bm25_b": BM25_B, "sparse_weight": SPARSE_WEIGHT, "dense_weight": DENSE_WEIGHT,
        "temperature": 0, "thinking": False,
    }
    require(all(frozen[key] == value for key, value in current_settings.items()),
            "Current retrieval or generation settings differ from the original run.")
    model_keys = ("provider", "requested_model", "response_models")
    totals = {method: [] for method in METHODS}
    table = []
    batches = {}

    for dataset in DATASETS:
        _, corpus_path, original_manifest = dataset_paths(dataset)
        manifests = {"evaluation": original_manifest, "extension": extension_path(dataset)}
        require(sha256(original_manifest) == frozen["datasets"][dataset]["manifest_sha256"],
                f"Original split has changed for {dataset}.")
        corpus_hash = sha256(corpus_path)
        require(corpus_hash == frozen["datasets"][dataset]["files"][corpus_path.name],
                f"Corpus has changed for {dataset}.")
        corpus = {chunk.chunk_id: " ".join(chunk.search_text.split()) for chunk in read_corpus(corpus_path)}
        combined = {method: [] for method in METHODS}
        seen_ids = set()
        batches[dataset] = {}

        for split, directory, size in (
            ("evaluation", original_dir, EVALUATION_SIZE), ("extension", extension_dir, EXTENSION_SIZE),
        ):
            samples = load_split(dataset, split)
            ids = {sample["id"] for sample in samples}
            require(len(samples) == len(ids) == size and not (ids & seen_ids),
                    f"Incorrect or overlapping question sample for {dataset}/{split}.")
            seen_ids.update(ids)
            manifest_path = manifests[split]
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            require(manifest["files"] == frozen["datasets"][dataset]["files"],
                    f"Source fingerprints differ for {dataset}/{split}.")
            batch = {"manifest": str(manifest_path.resolve()), "manifest_sha256": sha256(manifest_path), "methods": {}}
            records = {}
            for method in METHODS:
                path = completed_trace(directory, dataset, method, split=split, size=size)
                rows, stats = audit_batch(path, dataset, method, samples, corpus, split=split)
                require(all(stats[key] == frozen[key] for key in model_keys), f"Model changed for {path}.")
                if split == "evaluation":
                    require(stats["sha256"] == original_runs[dataset][method]["sha256"],
                            f"Original trace has changed: {path}.")
                records[method] = rows
                combined[method].extend(rows.values())
                batch["methods"][method] = {**stats, "file": str(path.resolve())}
            for question_id in ids:
                require(records["logic-rag"][question_id]["initial_dag"] == records["cache-rag"][question_id]["initial_dag"],
                        f"Initial DAG differs for {dataset}/{question_id}.")
            batches[dataset][split] = batch

        table.append(aggregate(LABELS[dataset], combined))
        for method in METHODS:
            totals[method].extend(combined[method])

    table.append(aggregate("合计", totals))
    summary_path = extension_dir / "combined-summary.json"
    write_json(summary_path, {"config": frozen, "batches": batches, "table": table})
    lines = [
        "# LogicRAG 两批实验汇总",
        "",
        f"每库合并原批 {EVALUATION_SIZE} 题和新增 {EXTENSION_SIZE} 题。两组使用 "
        f"`{frozen['requested_model']}`，逐题共享初始 DAG。EM 和 F1 从全部逐题分数计算，"
        "全库检索次数包括初查与补查。",
        "",
        "| 数据集 | 题数 | 无缓存 EM / F1（%） | 有缓存 EM / F1（%） | 无缓存全库检索 | 有缓存全库检索 | 净减少次数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        off, on = (row["methods"][method] for method in METHODS)
        lines.append(
            f"| {row['dataset']} | {row['questions']} | {off['em_percent']:.2f} / {off['f1_percent']:.2f} | "
            f"{on['em_percent']:.2f} / {on['f1_percent']:.2f} | {off['full_searches']} | {on['full_searches']} | "
            f"{row['searches_saved']} |"
        )
    lines += [
        "",
        "净减少次数为无缓存次数减有缓存次数。",
        "",
        f"[分批指标、原始日志索引与校验值]({summary_path.name})",
    ]
    path = extension_dir / "COMBINED-REPORT.md"
    with atomic_file(path) as temporary:
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
