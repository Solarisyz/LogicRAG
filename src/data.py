import json
from pathlib import Path
from random import Random

from config.config import (
    DATA_REPOSITORY,
    DATA_REVISION,
    DATASET_DIR,
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_DIR,
    EMBEDDING_REVISION,
    EVALUATION_SIZE,
    EXTENSION_SIZE,
    SAMPLE_SEED,
    SMOKE_SIZE,
)
from src.utils.files import fetch_file, sha256, write_json


def prepare_model() -> None:
    base_url = f"https://huggingface.co/{EMBEDDING_MODEL}/resolve/{EMBEDDING_REVISION}"
    for source in ("tokenizer.json", "onnx/model.onnx"):
        destination = EMBEDDING_MODEL_DIR / Path(source).name
        if not destination.is_file():
            fetch_file(f"{base_url}/{source}", destination)


def dataset_paths(dataset: str) -> tuple[Path, Path, Path]:
    return (
        DATASET_DIR / f"{dataset}.json",
        DATASET_DIR / f"{dataset}_corpus.json",
        DATASET_DIR / "splits" / f"{dataset}.json",
    )


def extension_path(dataset: str) -> Path:
    return DATASET_DIR / "splits" / f"{dataset}-extension.json"


def question_rows(questions_path: Path) -> tuple[list[dict], dict[str, int]]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(questions, list):
        raise ValueError(f"Expected a list of questions in {questions_path}.")
    by_id = {}
    for row, record in enumerate(questions):
        if not isinstance(record, dict):
            raise ValueError(f"Invalid question at row {row} in {questions_path}.")
        if not all(isinstance(record.get(key), str) and record[key].strip() for key in ("question", "answer")):
            raise ValueError(f"Question or answer missing at row {row} in {questions_path}.")
        question_id = str(record.get("_id") or record.get("id") or f"row-{row:06}")
        if question_id in by_id:
            raise ValueError(f"Duplicate question ID {question_id} in {questions_path}.")
        by_id[question_id] = row
    return questions, by_id


def prepare_dataset(dataset: str, *, download: bool) -> dict:
    questions_path, corpus_path, manifest_path = dataset_paths(dataset)
    source = f"https://raw.githubusercontent.com/{DATA_REPOSITORY}/{DATA_REVISION}/dataset"
    for path in (questions_path, corpus_path):
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"Dataset file missing: {path}. Run prepare --download.")
            fetch_file(f"{source}/{path.name}", path)

    _, by_id = question_rows(questions_path)
    sample_count = EVALUATION_SIZE + SMOKE_SIZE
    if len(by_id) < sample_count:
        raise ValueError(f"{dataset} needs at least {sample_count} eligible questions.")
    sampled_ids = Random(SAMPLE_SEED).sample(sorted(by_id), sample_count)
    manifest = {
        "dataset": dataset,
        "source": source,
        "source_revision": DATA_REVISION,
        "seed": SAMPLE_SEED,
        "files": {path.name: sha256(path) for path in (questions_path, corpus_path)},
        "evaluation": [{"id": qid, "row": by_id[qid]} for qid in sampled_ids[:EVALUATION_SIZE]],
        "smoke": [{"id": qid, "row": by_id[qid]} for qid in sampled_ids[EVALUATION_SIZE:]],
    }

    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(f"Input differs from the frozen manifest: {manifest_path}.")
    else:
        write_json(manifest_path, manifest)
    return manifest


def prepare_extension(dataset: str, *, download: bool = False) -> dict:
    original = prepare_dataset(dataset, download=download)
    questions_path, _, manifest_path = dataset_paths(dataset)
    questions, by_id = question_rows(questions_path)
    texts = [" ".join(row["question"].casefold().split()) for row in questions]
    excluded = original["evaluation"] + original["smoke"]
    seen_ids = {row["id"] for row in excluded}
    seen_texts = {texts[row["row"]] for row in excluded}
    eligible = []
    for question_id in sorted(by_id.keys() - seen_ids):
        normalized = texts[by_id[question_id]]
        if normalized not in seen_texts:
            eligible.append(question_id)
            seen_texts.add(normalized)
    if len(eligible) < EXTENSION_SIZE:
        raise ValueError(f"{dataset} has fewer than {EXTENSION_SIZE} unused questions.")

    sampled_ids = Random(SAMPLE_SEED).sample(eligible, EXTENSION_SIZE)
    extension = {
        "dataset": dataset, "source_revision": original["source_revision"], "seed": SAMPLE_SEED,
        "base_manifest_sha256": sha256(manifest_path), "files": original["files"],
        "extension": [{"id": qid, "row": by_id[qid]} for qid in sampled_ids],
    }
    path = extension_path(dataset)
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != extension:
            raise ValueError(f"Input differs from the frozen manifest: {path}.")
    else:
        write_json(path, extension)
    return extension


def load_split(dataset: str, split: str) -> list[dict]:
    questions_path, _, manifest_path = dataset_paths(dataset)
    path = extension_path(dataset) if split == "extension" else manifest_path
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if split == "extension" and manifest["base_manifest_sha256"] != sha256(manifest_path):
        raise ValueError(f"The original manifest changed since the extension was frozen: {manifest_path}.")
    if sha256(questions_path) != manifest["files"][questions_path.name]:
        raise ValueError(f"Questions do not match the frozen manifest: {questions_path}.")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    return [
        {"id": row["id"], "question": questions[row["row"]]["question"], "answer": questions[row["row"]]["answer"]}
        for row in manifest[split]
    ]


def smoke_question(dataset: str) -> str:
    return load_split(dataset, "smoke")[0]["question"]
