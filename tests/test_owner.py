"""Who may add jobs. Runs without any keys."""
import pytest
import streamlit
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

import rag.answer
import rag.config
import rag.connect

APP = str(rag.config.ROOT / "app.py")


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch):
    config = type("Config", (), {"gemini_api_key": "x", "answer_model": "x"})()
    monkeypatch.setattr(rag.config, "load_config", lambda: config)
    monkeypatch.setattr(rag.connect, "connect", lambda: (None, None))
    monkeypatch.setattr(rag.answer, "Answerer", lambda *args: None)


def add_page(monkeypatch, password):
    monkeypatch.setattr(rag.config, "settings", lambda: {"APP_PASSWORD": password})
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    # AppTest.switch_page only knows pages held in files; Streamlit names a page by its address.
    app._page_hash = calc_hash("add-a-past-job")
    app.run()
    return app


def test_without_a_password_an_online_copy_cannot_add_jobs(monkeypatch):
    real = streamlit.get_option  # online, the server listens on every address, not just localhost
    monkeypatch.setattr(streamlit, "get_option",
                        lambda key: "0.0.0.0" if key == "server.address" else real(key))
    app = add_page(monkeypatch, "")
    assert not app.exception
    assert [note.value for note in app.info] == ["Adding jobs is turned off on this site."]
    assert not app.text_area


def test_the_right_password_opens_the_form(monkeypatch):
    app = add_page(monkeypatch, "open-sesame")
    assert not app.text_area
    app.text_input[0].set_value("wrong").run()
    assert app.error and not app.text_area
    app.text_input[0].set_value("open-sesame").run()
    assert not app.exception and app.text_area
