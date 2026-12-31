"""Runs without any keys: fake versions stand in for Gemini and Pinecone."""
import pytest
from PIL import Image

from rag.config import ConfigError, load_config
from rag.split import image_for_gemini, kind_of, split_text


def test_long_text_is_split_with_overlap():
    words = [str(n) for n in range(1000)]
    pieces = split_text(" ".join(words))
    assert [len(p.split()) for p in pieces] == [500, 500, 100]
    assert pieces[0].split()[-50:] == pieces[1].split()[:50]


def test_empty_text_makes_no_pieces():
    assert split_text("   ") == []


def test_file_kinds():
    from pathlib import Path
    assert kind_of(Path("a.MD")) == "text"
    assert kind_of(Path("a.JPEG")) == "image"
    assert kind_of(Path("a.mp3")) is None


@pytest.mark.parametrize("name", ["shot.bmp", "photo.webp"])
def test_bmp_and_webp_are_converted_to_png(tmp_path, name):
    path = tmp_path / name
    Image.new("RGB", (8, 8), "red").save(path)
    data, mime_type = image_for_gemini(path, path.read_bytes())
    assert mime_type == "image/png"
    assert data.startswith(b"\x89PNG")


def test_missing_keys_are_named(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=\nPINECONE_API_KEY=\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="GEMINI_API_KEY and PINECONE_API_KEY"):
        load_config(env)
