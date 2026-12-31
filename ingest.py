"""Add everything in the media folder: python ingest.py"""
import hashlib
from pathlib import Path

from rag.config import MEDIA_DIR, ROOT, ConfigError, load_config
from rag.embed import Embedder
from rag.split import SUPPORTED, kind_of, pieces_of
from rag.store import FIELD, Store


def connect() -> tuple[Embedder, Store]:
    config = load_config()
    return (
        Embedder(config.gemini_api_key, config.model, config.dimensions),
        Store(config.pinecone_api_key, config.index_name, config.dimensions),
    )


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def add_file(path: Path, embedder, store, root: Path = ROOT) -> int:
    """Save one file and return how many pieces it made. Unchanged files are skipped."""
    kind = kind_of(path)
    if kind is None:
        raise ValueError(f"{path.name}: only {', '.join(SUPPORTED)} files work so far.")

    data = path.read_bytes()
    name = path.relative_to(root).as_posix()
    # IDs start with the file's location, so an edited file can replace its old pieces.
    location = _digest(name.encode("utf-8"))
    prefix = f"{location}-{_digest(data)}-"

    pieces = pieces_of(path, data)
    ids = [f"{prefix}{n}" for n in range(len(pieces))]
    existing = set(store.ids_starting(f"{location}-"))

    if not set(ids) <= existing:
        documents = []
        for n, (doc_id, (content, words)) in enumerate(zip(ids, pieces)):
            vector = embedder.document(path.stem, content) if kind == "text" else embedder.media(*content)
            document = {"_id": doc_id, FIELD: vector, "kind": kind, "path": name, "piece": n + 1}
            if words:
                document["text"] = words
            documents.append(document)
        store.save(documents)

    stale = sorted(existing - set(ids))
    if stale:
        store.delete(stale)
    return len(ids)


def main() -> None:
    try:
        embedder, store = connect()
    except ConfigError as error:
        raise SystemExit(str(error))
    # media/jobs belongs to the job form, which stores those photos with their prices.
    everything = sorted(p for p in MEDIA_DIR.rglob("*")
                        if p.is_file() and p.relative_to(MEDIA_DIR).parts[0] != "jobs")
    files = [p for p in everything if kind_of(p)]
    for path in everything:
        if not kind_of(path):
            print(f"{path.name}: skipped, this type is not supported yet")
    if not files:
        print(f"Nothing to add. Put {', '.join(SUPPORTED)} files in {MEDIA_DIR}")
    for path in files:
        try:
            print(f"{path.name}: {add_file(path, embedder, store)} piece(s)")
        except Exception as error:  # carry on with the other files
            print(f"{path.name}: failed - {error}")


if __name__ == "__main__":
    main()
