"""Settings read from the .env file."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
MEDIA_DIR = ROOT / "media"
REQUIRED = ("GEMINI_API_KEY", "PINECONE_API_KEY")


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Config:
    gemini_api_key: str
    pinecone_api_key: str
    index_name: str
    model: str
    dimensions: int
    answer_model: str


def settings(env_file: Path = ROOT / ".env") -> dict[str, str]:
    """The environment, with anything written in the .env file taking priority."""
    # utf-8-sig copes with the invisible mark Notepad can add to a file.
    values = {**os.environ, **dotenv_values(env_file, encoding="utf-8-sig")}
    return {k: (v or "").strip() for k, v in values.items()}


def load_config(env_file: Path = ROOT / ".env") -> Config:
    values = settings(env_file)
    missing = [name for name in REQUIRED if not values.get(name)]
    if missing:
        raise ConfigError(f"Add {' and '.join(missing)} to the .env file, or to your host's environment settings.")
    return Config(
        gemini_api_key=values["GEMINI_API_KEY"],
        pinecone_api_key=values["PINECONE_API_KEY"],
        index_name=values.get("PINECONE_INDEX_NAME") or "multimodal-rag",
        model=values.get("EMBEDDING_MODEL") or "gemini-embedding-2",
        dimensions=int(values.get("EMBEDDING_DIMENSIONS") or 1536),
        answer_model=values.get("ANSWER_MODEL") or "gemini-3.5-flash-lite",
    )
