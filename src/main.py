import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from config.config import DATASETS, FULL_TOP_K
from src.data import prepare_dataset, prepare_extension, prepare_model, smoke_question


def emit(value: object) -> None:
    print(json.dumps(value, ensure_ascii=True, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="LogicRAG")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Freeze question splits and fetch public files.")
    prepare.add_argument("--download", action="store_true", help="Fetch missing dataset files.")
    prepare.add_argument("--model", action="store_true", help="Fetch the CPU MiniLM weights.")
    prepare.add_argument("--extension", action="store_true", help="Freeze the additional 100 questions per dataset.")
    index = commands.add_parser("index", help="Build or verify both persistent embedding indexes.")
    index.add_argument("--dataset", choices=DATASETS)
    search = commands.add_parser("search", help="Run the hybrid full-corpus retriever.")
    search.add_argument("--dataset", choices=DATASETS, required=True)
    search.add_argument("--query", help="Defaults to the first held-out smoke question.")
    search.add_argument("--top-k", type=int, default=FULL_TOP_K)
    commands.add_parser("smoke-api", help="Check text and JSON chat completions.")
    evaluate = commands.add_parser("evaluate", help="Run EM/F1 on a frozen question split.")
    evaluate.add_argument("--dataset", choices=DATASETS, required=True)
    evaluate.add_argument("--variant", choices=("direct-qa", "logic-rag"), required=True)
    evaluate.add_argument("--split", choices=("smoke", "evaluation", "extension"), default="smoke")
    evaluate.add_argument("--limit", type=int)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--cache", action=argparse.BooleanOptionalAction, default=False)
    evaluate.add_argument("--reuse-plans", type=Path, help="Replay initial DAGs from a previous RAG JSONL.")
    evaluate.add_argument("--workers", type=int, default=1, help="Concurrent questions within this run.")
    evaluate.add_argument("--resume-from", type=Path, help="Copy completed rows from a compatible run and retry the rest.")
    report = commands.add_parser("report", help="Audit the full phase 4 runs and write their report.")
    report.add_argument("--directory", type=Path, default=Path("result/phase4"))
    report.add_argument("--extension-directory", type=Path, help="Combine the original and extension RAG runs.")
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            for dataset in DATASETS:
                if args.extension:
                    extension = prepare_extension(dataset, download=args.download)
                    emit({"dataset": dataset, "extension": len(extension["extension"])})
                    continue
                manifest = prepare_dataset(dataset, download=args.download)
                emit({
                    "dataset": dataset,
                    "evaluation": len(manifest["evaluation"]),
                    "smoke": len(manifest["smoke"]),
                    "files": manifest["files"],
                })
            if args.model:
                prepare_model()
        elif args.command == "smoke-api":
            from src.utils.llm import smoke_api

            emit(smoke_api())
        elif args.command == "evaluate":
            from src.evaluation.evaluation import evaluate

            summary = evaluate(
                args.dataset, args.split, args.variant, args.output, args.limit,
                cache_enabled=args.cache, reuse_plans=args.reuse_plans,
                workers=args.workers, resume_from=args.resume_from,
            )
            emit(summary)
            return 1 if summary["failed"] else 0
        elif args.command == "report":
            if args.extension_directory is None:
                from src.evaluation.report import make_report

                make_report(args.directory)
                report_path = args.directory / "REPORT.md"
            else:
                from src.evaluation.combined_report import make_combined_report

                report_path = make_combined_report(args.directory, args.extension_directory)
            emit({"report": str(report_path.resolve())})
        else:
            from src.retrieval.corpus import CorpusIndex
            from src.retrieval.minilm import MiniLM

            encoder = MiniLM()
            if args.command == "index":
                datasets = (args.dataset,) if args.dataset else DATASETS
                for dataset in datasets:
                    corpus = CorpusIndex.load(dataset, encoder)
                    emit({
                        "dataset": dataset,
                        "chunks": len(corpus.chunks),
                        "shape": list(corpus.vectors.shape),
                        "index": str(corpus.path),
                        "corpus_sha256": corpus.corpus_sha256,
                    })
            else:
                from src.retrieval.hybrid import HybridRetriever

                query = args.query if args.query is not None else smoke_question(args.dataset)
                corpus = CorpusIndex.load(args.dataset, encoder)
                hits = HybridRetriever(corpus, encoder).search(query, args.top_k)
                emit({
                    "dataset": args.dataset,
                    "query": query,
                    "hits": [asdict(hit) for hit in hits],
                })
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
