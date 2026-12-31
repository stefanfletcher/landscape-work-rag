"""PDF and video handling. Runs without any keys."""
import io
import struct

import pytest
from pypdf import PdfReader, PdfWriter

from ingest import add_file
from rag.split import pdf_pages, video_seconds
from test_stage1 import FakeEmbedder, FakeStore


def movie_header(seconds: int) -> bytes:
    # "mvhd", version and flags, two timestamps, then ticks per second and length in ticks.
    return b"mvhd" + bytes(12) + struct.pack(">II", 1000, seconds * 1000)


def two_page_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.add_blank_page(200, 200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_is_split_into_single_pages():
    pages = pdf_pages(two_page_pdf())
    assert [len(PdfReader(io.BytesIO(page)).pages) for page, _ in pages] == [1, 1]


def test_video_length_is_read():
    assert video_seconds(movie_header(17)) == 17
    assert video_seconds(b"not a video") is None


def test_long_video_is_refused_before_anything_is_sent(tmp_path):
    clip = tmp_path / "long.mp4"
    clip.write_bytes(movie_header(121))
    embedder = FakeEmbedder()
    with pytest.raises(ValueError, match="120 seconds"):
        add_file(clip, embedder, FakeStore(), root=tmp_path)
    assert embedder.calls == 0


def test_short_video_is_one_piece(tmp_path):
    clip = tmp_path / "short.mp4"
    clip.write_bytes(movie_header(17))
    assert add_file(clip, FakeEmbedder(), FakeStore(), root=tmp_path) == 1
