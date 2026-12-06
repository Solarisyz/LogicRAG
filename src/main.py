import argparse
import json
import sys
from dataclasses import asdict

from config.config import DATASETS, FULL_TOP_K
from src.data import prepare_dataset, prepare_model, smoke_question


def emit(value: object) -> None:
    print(json.dumps(value, ensure_ascii=True, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="LogicRAG phase 1")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Freeze question splits and fetch public files.")
    prepare.add_argument("--download", action="store_true", help="Fetch missing dataset files.")
    prepare.add_argument("--model", action="store_true", help="Fetch the CPU MiniLM weights.")
    index = commands.add_parser("index", help="Build or verify both persistent embedding indexes.")
    index.add_argument("--dataset", choices=DATASETS)
    search = commands.add_parser("search", help="Run the hybrid full-corpus retriever.")
    search.add_argument("--dataset", choices=DATASETS, required=True)
    search.add_argument("--query", help="Defaults to the first held-out smoke question.")
    search.add_argument("--top-k", type=int, default=FULL_TOP_K)
    commands.add_parser("smoke-api", help="Check text and JSON chat completions.")
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            for dataset in DATASETS:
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
