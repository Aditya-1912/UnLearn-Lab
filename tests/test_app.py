from streamlit.testing.v1 import AppTest
from pages.views import PAGES


def test_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("UNLEARN_RESULTS", str(tmp_path))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Results unavailable"


def test_pages():
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception and app.title[0].value == "Deletion audit"
    for page in PAGES:
        app.radio[0].set_value(page).run()
        assert not app.exception and app.title
        if page == "Deletion Request":
            box = next(b for b in app.selectbox if b.label == "Recorded request")
            box.select(box.options[1]).run()
            assert not app.exception
            assert not any("AUC" in m.value for m in app.markdown)
        if page == "MIA Audit":
            for choice in ("finetune", "ascent"):
                next(b for b in app.selectbox if b.label == "Deletion method").set_value(
                    choice
                ).run()
                assert not app.exception
