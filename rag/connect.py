"""One place to connect to Gemini and Pinecone."""
from rag.config import load_config
from rag.embed import Embedder
from rag.store import Store


def connect() -> tuple[Embedder, Store]:
    config = load_config()
    return (
        Embedder(config.gemini_api_key, config.model, config.dimensions),
        Store(config.pinecone_api_key, config.index_name, config.dimensions),
    )
