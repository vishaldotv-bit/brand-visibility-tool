"""Drives the real screens with a stand-in for the AI. No API key needed."""
import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import visibility_core as core
from visibility_core import Reply


@pytest.fixture
def app(monkeypatch):
    def call(provider, key, model, prompt, search, system):
        if system:
            if "product 3" in prompt:
                raise RuntimeError("provider exploded with key " + key)
            return Reply(text="Mamaearth then mCaffeine" if "1" in prompt else "Mamaearth", searched=False)
        if "NON-BRANDED" in prompt:
            return Reply(text=json.dumps([f"best product {i} brands in India" for i in range(10)]))
        return Reply(text=json.dumps([{"priority": "High", "issue": "Missing", "evidence": "Lost 5 out of 9 queries",
                                       "action": "Do something"}]))
    monkeypatch.setattr(core, "_call_once", call)
    at = AppTest.from_file(str(APP / "brand_visibility_dashboard.py"), default_timeout=60).run()
    assert not at.exception
    return at


def by_label(items, label):
    return next(i for i in items if i.label.startswith(label))


def fill(at, key="sekret"):
    by_label(at.text_input, "API key").input(key)
    by_label(at.text_input, "Your brand").input("mCaffeine")
    by_label(at.text_area, "Competitors").input("Mamaearth | mamaearth.in\nPilgrim")
    by_label(at.button, "🚀").click()
    return at.run()


def labels(at):
    return [d.proto.label for d in at.get("download_button")]


def test_empty_form_explains_what_is_missing(app):
    by_label(app.button, "🚀").click()
    app.run()
    assert "Enter your brand name" in app.error[0].value and "API key" in app.error[0].value


def test_report_is_locked_until_a_person_signs_off(app):
    at = fill(app)
    assert not at.exception
    text = " ".join(w.value for w in at.warning)
    assert "1 of 10 queries failed" in text and "sekret" not in text
    assert "5 out of 9" in text  # the wrong count is flagged
    sign = lambda: by_label(at.button, "✅")
    assert sign().disabled and not any("client report" in x for x in labels(at))
    by_label(at.radio, "Decision").set_value("Approve")
    by_label(at.text_input, "Reviewer name").input("Asha")
    by_label(at.text_input, "Reviewer role").input("Analyst")
    at.run()
    assert not sign().disabled and not any("client report" in x for x in labels(at))
    sign().click()
    at.run()
    assert any("client report" in x for x in labels(at))
    assert any("AI-generated; reviewed by Asha, Analyst" in s.value for s in at.success)
    by_label(at.text_area, "Action").input("Changed after sign-off")
    at.run()
    assert not any("client report" in x for x in labels(at))


def test_two_assistants_side_by_side(app):
    app.multiselect[0].set_value(["Groq (free)", "OpenAI"]).run()
    for box in [t for t in app.text_input if t.label == "API key"]:
        box.input("k")
    by_label(app.text_input, "Your brand").input("mCaffeine")
    by_label(app.text_area, "Competitors").input("Mamaearth\nPilgrim")
    by_label(app.button, "🚀").click()
    app.run()
    assert not app.exception
    assert any("side by side" in s.value for s in app.subheader)
    assert any("only 0 of 9 answers used it" in w.value for w in app.warning)
    by_label(app.radio, "Show details for").set_value("OpenAI")
    app.run()
    assert not app.exception


def test_demo_is_labelled(app):
    by_label(app.button, "👀").click()
    app.run()
    assert not app.exception and "made up" in app.warning[0].value
