"""The chat page, with Pinecone and Gemini replaced by stand-ins."""
import io
import re
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import rag.answer
import rag.config
import rag.connect
import rag.jobs

APP = str(rag.config.ROOT / "app.py")


def job(job_id, title, score):
    return {"job_id": job_id, "title": title, "price": 450.0, "price_type": "Quoted", "vat": "",
            "score": score, "files": []}


@pytest.fixture
def calls(monkeypatch):
    seen = {}

    class FakeAnswerer:
        def __init__(self, *args):
            pass

        def job_answer(self, question, photos, matches, folder, history):
            seen.update(question=question, photos=photos, matches=matches, history=history)
            return "About a day."

    config = type("Config", (), {"gemini_api_key": "x", "answer_model": "x"})()
    monkeypatch.setattr(rag.config, "load_config", lambda: config)
    monkeypatch.setattr(rag.connect, "connect", lambda: (None, None))
    monkeypatch.setattr(rag.answer, "Answerer", FakeAnswerer)
    monkeypatch.setattr(rag.jobs, "find_jobs",
                        lambda *args: [job("patio", "Patio", 0.6), job("oak", "Oak", 0.59)])
    return seen


def photo():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "green").save(buffer, "JPEG")
    return buffer.getvalue()


def open_chat(app):
    """The site opens on the home page, so go to the chat the way a visitor does."""
    app.run()
    app.button(key="estimate-top").click().run()


def test_the_home_page_comes_first_and_needs_no_services(calls, monkeypatch):
    def broken():
        raise RuntimeError("Pinecone is down")

    monkeypatch.setattr(rag.connect, "connect", broken)
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()

    assert not app.exception and not app.error and not app.chat_input
    assert [button.label for button in app.button] == ["Get a Free Estimate"]
    # Every photo the home page asks for is there to be served.
    wanted = re.findall(r'src="app/static/([^"]+)"', "".join(part.proto.body for part in app.get("html")))
    assert len(wanted) == 6 and all((Path(APP).parent / "static" / name).is_file() for name in wanted)


def test_follow_up_keeps_the_photo_and_its_job(calls):
    app = AppTest.from_file(APP, default_timeout=30)
    app.session_state["chat"] = [{"question": "", "photos": [photo()], "answer": "Like the oak job.",
                                  "cards": [job("oak", "Oak", 0.98)], "more": []}]
    open_chat(app)
    app.chat_input[0].set_value("How long would it take?").run()

    assert not app.exception
    assert [match["job_id"] for match in calls["matches"]] == ["oak", "patio"]
    assert calls["photos"] and calls["history"] == [("", "Like the oak job.")]
    turn = app.session_state["chat"][-1]
    assert turn["cards"] == [] and [match["job_id"] for match in turn["more"]] == ["patio"]


def test_a_photo_match_shows_as_a_percentage(calls):
    app = AppTest.from_file(APP, default_timeout=30)
    app.session_state["chat"] = [{"question": "", "photos": [photo()], "answer": "",
                                  "cards": [job("oak", "Oak", 0.996)], "more": []}]
    open_chat(app)

    assert not app.exception
    assert any("99% match" in text.value for text in app.markdown)


def test_first_question_shows_matching_jobs_and_no_cost(calls):
    app = AppTest.from_file(APP, default_timeout=30)
    open_chat(app)
    app.chat_input[0].set_value("Have you laid patios?").run()

    assert not app.exception
    assert [match["job_id"] for match in app.session_state["chat"][-1]["cards"]] == ["patio", "oak"]
    assert not [heading for heading in app.subheader if "Expected cost" in heading.value]
