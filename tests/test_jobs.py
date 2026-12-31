"""Past job storage. Runs without any keys."""
import io
import json

from PIL import Image

from rag.jobs import (AFTER, BEFORE, DETAILS, describe, expected_cost, find_jobs, missing_fields,
                      prepare_photo, save_job)

JOB = {"title": "Oak", "work_types": ["Pruning"], "description": "Trimmed", "price": 450.0,
       "price_type": "Quoted", "notes": ""}


def photo(colour="green", size=(400, 300)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, "PNG")
    return buffer.getvalue()


class FakeEmbedder:
    def media(self, data, mime_type):
        return [1.0]

    def document(self, title, text):
        return [2.0]

    def query(self, question):
        return [3.0]


class FakeStore:
    def __init__(self, namespace="", saved=None):
        self.namespace, self.saved = namespace, {} if saved is None else saved

    def in_namespace(self, namespace):
        return FakeStore(namespace, self.saved)

    def save(self, documents):
        for document in documents:
            self.saved[(self.namespace, document["_id"])] = document

    def search(self, vector, top_k, fields):
        return [{"namespace": self.namespace, "job_id": "x", "score": 1.0}]


def test_large_photos_are_shrunk_to_jpeg():
    with Image.open(io.BytesIO(prepare_photo(photo(size=(4000, 3000))))) as image:
        assert image.format == "JPEG"
        assert image.size == (2048, 1536)


def test_saving_a_job_stores_both_photos_and_the_details(tmp_path):
    store = FakeStore()
    job_id, _ = save_job(JOB, photo("green"), photo("brown"), FakeEmbedder(), store, folder=tmp_path)
    save_job(JOB, photo("green"), photo("brown"), FakeEmbedder(), store, folder=tmp_path)
    assert sorted(store.saved) == sorted((area, job_id) for area in (BEFORE, AFTER, DETAILS))
    assert store.saved[(BEFORE, job_id)]["price"] == 450.0
    assert "notes" not in store.saved[(BEFORE, job_id)]
    assert json.loads((tmp_path / job_id / "job.json").read_text(encoding="utf-8"))["title"] == "Oak"
    assert (tmp_path / job_id / "after.jpg").is_file()


def test_a_photo_is_matched_against_before_photos_and_words_against_details():
    assert find_jobs("", photo(), FakeEmbedder(), FakeStore())[0]["namespace"] == BEFORE
    assert find_jobs("hedges", None, FakeEmbedder(), FakeStore())[0]["namespace"] == DETAILS


def test_expected_cost_comes_from_the_similar_jobs():
    assert expected_cost([{"price": 450.0}]) == "Expected cost: £450, based on 1 similar job."
    assert expected_cost([{"price": 600.0}, {"price": 450.0}]) == (
        "Expected cost: £450 to £600, based on 2 similar jobs.")
    assert "VAT differently" in expected_cost([{"price": 1.0, "vat": "Plus VAT"}, {"price": 1.0}])
    assert expected_cost([]) == ""


def test_missing_details_are_named():
    assert missing_fields(JOB, b"x", b"x") == []
    assert missing_fields({}, None, None) == [
        "a before photo", "an after photo", "a job name", "the type of work", "what was done", "the price"]


def test_description_skips_empty_fields():
    text = describe(JOB)
    assert "Price in pounds: 450.00" in text
    assert "Notes" not in text


def test_with_several_photos_each_job_keeps_its_best_score():
    scores = iter([0.4, 0.9])

    class Store(FakeStore):
        def in_namespace(self, namespace):
            store = Store(namespace, self.saved)
            return store

        def search(self, vector, top_k, fields):
            if self.namespace != BEFORE:
                return []
            return [{"job_id": "x", "score": next(scores)}]

    found = find_jobs("", [photo("green"), photo("brown")], FakeEmbedder(), Store())
    assert [(job["job_id"], job["score"]) for job in found] == [("x", 0.9)]
