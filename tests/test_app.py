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


def test_full_results_and_seed(monkeypatch):
    monkeypatch.delenv("UNLEARN_RESULTS", raising=False)
    app = AppTest.from_file("app.py", default_timeout=40).run()
    assert not app.exception
    assert next(b for b in app.selectbox if b.label == "Evidence").value == "full"
    assert any("0.03 AUC" in x.value for x in app.info)
    next(b for b in app.selectbox if b.label == "Training seed").set_value(3).run()
    assert not app.exception and any("seed 3" in x.value for x in app.caption)
    app.radio[0].set_value("Method Comparison").run()
    next(b for b in app.selectbox if b.label == "Deletion method").set_value("ascent").run()
    assert not app.exception
    assert any("DOES NOT MEET CRITERIA" in x.value for x in app.markdown)
    next(b for b in app.selectbox if b.label == "Evidence").set_value("smoke").run()
    assert not app.exception and any("Synthetic" in x.value for x in app.info)
