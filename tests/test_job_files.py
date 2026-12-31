"""Extra files kept with a job. Runs without any keys."""
import io
import zipfile
from pathlib import Path

from rag.jobs import BEFORE, DETAILS, FILES, find_jobs, job_files, save_job
from rag.split import read_text
from test_jobs import JOB, FakeEmbedder, FakeStore, photo


def word_file(*paragraphs) -> bytes:
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in paragraphs)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as document:
        document.writestr("word/document.xml", f'<w:document xmlns:w="{w}"><w:body>{body}</w:body></w:document>')
    return buffer.getvalue()


def test_word_files_are_read():
    assert read_text(Path("quote.docx"), word_file("Skip hire", "120 pounds")) == "Skip hire\n120 pounds"


def test_extra_files_are_kept_and_made_searchable(tmp_path):
    store = FakeStore()
    job_id, problems = save_job(JOB, photo("green"), photo("brown"), FakeEmbedder(), store, tmp_path,
                                files=[("quote.docx", word_file("Skip hire")), ("../sneaky.txt", b"hello"),
                                       ("plan.xyz", b"?")])
    assert [p.name for p in job_files(job_id, tmp_path)] == ["plan.xyz", "quote.docx", "sneaky.txt"]
    saved = [d for (area, _), d in store.saved.items() if area == FILES]
    assert sorted(d["file"] for d in saved) == ["quote.docx", "sneaky.txt"]
    assert problems == ["plan.xyz: kept with the job, but this type cannot be searched."]


class SearchStore:
    """Returns prepared results for each part of the index."""

    def __init__(self, results, namespace=""):
        self.results, self.namespace = results, namespace

    def in_namespace(self, namespace):
        return SearchStore(self.results, namespace)

    def search(self, vector, top_k, fields):
        return [dict(r) for r in self.results.get(self.namespace, [])]


def test_words_search_inside_files_and_photos_keep_their_score(tmp_path):
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "job.json").write_text('{"job_id": "b", "title": "Patio", "price": 900}', encoding="utf-8")
    store = SearchStore({
        DETAILS: [{"job_id": "a", "score": 0.5, "title": "Oak"}],
        BEFORE: [{"job_id": "a", "score": 0.8, "title": "Oak"}],
        FILES: [{"job_id": "b", "score": 0.7, "file": "quote.docx"}],
    })
    by_words = find_jobs("skip hire cost", None, FakeEmbedder(), store, folder=tmp_path)
    assert [(j["title"], j["score"]) for j in by_words] == [("Patio", 0.7), ("Oak", 0.5)]
    assert by_words[0]["files"][0]["file"] == "quote.docx"
    by_photo = find_jobs("", photo(), FakeEmbedder(), store, folder=tmp_path)
    assert [(j["title"], j["score"], j["files"]) for j in by_photo] == [("Oak", 0.8, [])]
