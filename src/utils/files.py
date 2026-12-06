import hashlib
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


@contextmanager
def atomic_file(destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_file(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "LogicRAG-phase1"})
    with urlopen(request, timeout=60) as source, atomic_file(destination) as temporary:
        expected_size = source.headers.get("Content-Length")
        with temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        if expected_size is not None and temporary.stat().st_size != int(expected_size):
            raise OSError(f"Incomplete download: {url}")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    with atomic_file(path) as temporary:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
