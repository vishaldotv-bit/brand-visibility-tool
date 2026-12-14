"""Run from the app folder: python -m pytest tests"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import visibility_core as core
from visibility_core import Assistant, Reply

BRANDS = [core.make_brand("mCaffeine", "https://www.mcaffeine.com/"), core.make_brand("Pilgrim", "https://discoverpilgrim.com/"),
          core.make_brand("Mamaearth", "https://mamaearth.in/"), core.make_brand("The Body Shop", "https://www.thebodyshop.in/")]
NAMES = [b["name"] for b in BRANDS]
GROQ = Assistant("Groq (free)", "k", "openai/gpt-oss-120b")


def rec(query, text, error=""):
    return {"query": query, "error": error, **asdict(Reply(text=text)), "answer": text}


def screenshot_run():
    """The same counts as the team's real mCaffeine screenshots: 3, 0, 6 and 1 mentions in 10 queries."""
    m, e, b = "mCaffeine", "Mamaearth", "The Body Shop"
    rows = [[m], [e, m], [e], [], [e], [], [e, b], [e], [e, m], []]
    return core.analyse([rec(f"buyer query number {i}", ", ".join(r) or "Other brands") for i, r in enumerate(rows)], BRANDS)


def test_scores_match_the_screenshots():
    s = core.summarise(screenshot_run(), NAMES).set_index("Brand")
    assert list(s["Share of Model %"]) == [30.0, 0.0, 60.0, 10.0]
    assert s.loc["mCaffeine", "Visibility %"] == 30.0
    d = core.competitor_diagnostics(screenshot_run(), NAMES).set_index("Competitor")
    assert list(d.loc["Mamaearth"]) == [4, 2, 6]


def test_wrong_count_from_the_screenshot_is_caught():
    df = screenshot_run()
    assert core.check_fix({"evidence": "Mamaearth beat mCaffeine on 6 out of 7 missed queries"}, df, NAMES)
    assert not core.check_fix({"evidence": "Mamaearth appeared in 4 of the 7 missed queries, and in 60% overall"}, df, NAMES)
    assert core.check_fix({"evidence": "missing from 'best invented query about hair oil brands'"}, df, NAMES)


def test_matching_variants():
    n = lambda text, b: core.count_mentions(text, b)[0]
    assert n("Try Body Shop or THE BODY SHOP.", BRANDS[3]) == 2
    assert n("Visit mamaearth.in today", BRANDS[2]) == 1
    assert n("Mamaearthy things", BRANDS[2]) == 0
    assert n("[Mamaearth](https://mamaearth.in/x)", BRANDS[2]) == 1
    assert n("मामाअर्थ अच्छा है", core.make_brand("Mamaearth", aliases="मामाअर्थ")) == 1
    assert n("L’Oréal Paris", core.make_brand("L'Oréal")) == 1


def test_common_word_brand():
    text = "Pilgrim makes serums. A pilgrim walks."
    assert core.count_mentions(text, core.make_brand("Pilgrim"))[0] == 2
    assert core.count_mentions(text, core.make_brand("Pilgrim", exact_case=True))[0] == 1


def test_failed_queries_are_not_scored():
    df = core.analyse([rec("a", "mCaffeine"), rec("b", "", error="boom")], BRANDS)
    assert core.summarise(df, NAMES).iloc[0]["Visibility %"] == 100.0
    assert "failed" in core.query_status(df.iloc[1], NAMES)[1]


def fake_call(errors):
    seen = []

    def call(provider, key, model, prompt, search, system):
        seen.append((model, search))
        if errors:
            raise RuntimeError(errors.pop(0))
        return Reply(text="ok", searched=search)
    return call, seen


def test_rate_limit_waits_and_keeps_search_on():
    call, seen = fake_call(["429 quota exceeded for search"])
    waits = []
    r = core.ask(GROQ, "q", use_search=True, call=call, sleep=waits.append)
    assert r.searched and waits == [8] and not r.notes


def test_withdrawn_model_falls_back_and_says_so():
    call, seen = fake_call(["404 model not found"])
    r = core.ask(GROQ, "q", call=call)
    assert r.model == "openai/gpt-oss-20b" and "not available" in r.notes[0]


def test_refused_search_is_reported():
    call, seen = fake_call(["400 browser_search tool not enabled"])
    r = core.ask(GROQ, "q", use_search=True, call=call)
    assert not r.searched and "Web search was refused" in r.notes[0]


def test_dropped_connection_is_retried():
    call, seen = fake_call(["Request timed out"])
    waits = []
    assert core.ask(GROQ, "q", call=call, sleep=waits.append).text == "ok" and waits == [8]


def test_bad_key_stops_at_once():
    call, seen = fake_call(["401 Invalid API Key", "x"])
    with pytest.raises(RuntimeError):
        core.ask(GROQ, "q", call=call)
    assert len(seen) == 1


def test_gemini_never_claims_search():
    assert not Assistant("Google Gemini (free)", "k", "m", use_search=True).wants_search()


def test_queries_that_name_a_brand_are_replaced():
    batches = [["best Mamaearth serum", "best serum brands in India"], ["top sunscreen brands in India"]]

    def ask_fn(a, prompt, **k):
        return Reply(text=json.dumps(batches.pop(0)))
    queries, replies = core.write_queries(GROQ, BRANDS, n=2, ask_fn=ask_fn)
    assert queries == ["best serum brands in India", "top sunscreen brands in India"] and len(replies) == 2


def fake_ai(a, prompt, use_search=False, system=None):
    if system:
        return Reply(text="Mamaearth, then mCaffeine", searched=use_search, tokens_in=10, tokens_out=5, cost_usd=0.01)
    if "NON-BRANDED" in prompt:
        return Reply(text=json.dumps([f"best product {i} brands in India" for i in range(10)]), cost_usd=0.01)
    return Reply(text=json.dumps([{"priority": "High", "issue": "x<script>", "evidence": "y", "action": "z"}] * 7), cost_usd=0.01)


def test_whole_run_on_two_assistants_and_saved_file():
    run = core.run_check([GROQ, Assistant("OpenAI", "SECRETKEY", "gpt-6-luna")], BRANDS, "India", "skincare", ask_fn=fake_ai)
    assert [r["usage"]["calls"] for r in run["results"]] == [12, 11]
    assert run["results"][0]["usage"]["cost_usd"] == pytest.approx(0.12)
    assert len(run["results"][0]["fixes"]) == 5
    raw = json.dumps(run)
    assert "SECRETKEY" not in raw
    again = core.load_run(raw)
    table, reason = core.change_since(again, run, "OpenAI")
    assert (table["Visibility % change"] == 0).all()
    page = core.client_report(run, run["results"][0], run["results"][0]["fixes"][:1], "A <b>", "Analyst", "14 Dec 2026")
    assert "<script>" not in page and "A &lt;b&gt;" in page and "AI-generated; reviewed by" in page
    with pytest.raises(ValueError):
        core.load_run('{"hello": 1}')


def test_bad_input_is_refused():
    assert core.validate_brands([core.make_brand("")])
    assert core.validate_brands([core.make_brand("A")] + [core.make_brand(f"B{i}") for i in range(20)])
    assert not core.validate_brands(BRANDS)


def test_demo_numbers():
    run = core.demo_run()
    names = [b["name"] for b in run["brands"]]
    df = core.analyse(run["results"][0]["records"], run["brands"])
    good, bad = run["results"][0]["fixes"]
    assert not core.check_fix(good, df, names) and core.check_fix(bad, df, names)
