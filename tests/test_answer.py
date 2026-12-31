"""Choosing and packaging sources. Runs without any keys."""
from PIL import Image

from rag.answer import build_request, relevant


def match(path, score, kind="text", piece=1, text="words"):
    return {"path": path, "score": score, "kind": kind, "piece": piece, "text": text}


def test_weak_matches_are_left_out():
    matches = [match("a.txt", 0.70), match("b.txt", 0.60), match("c.txt", 0.50)]
    assert [m["path"] for m in relevant(matches)] == ["a.txt", "b.txt"]


def test_sources_are_numbered_and_named(tmp_path):
    Image.new("RGB", (8, 8), "red").save(tmp_path / "red.png")
    contents, used = build_request(
        "what colour?", [match("red.png", 0.7, kind="image"), match("note.txt", 0.65)], tmp_path
    )
    assert used == ["red.png", "note.txt"]
    assert contents[0] == "Source 1: red.png"
    assert contents[1].inline_data.mime_type == "image/png"
    assert contents[-1] == "Question: what colour?"


def test_a_deleted_file_is_skipped(tmp_path):
    _, used = build_request("q", [match("gone.png", 0.7, kind="image")], tmp_path)
    assert used == []
