"""Twin Analyst: tools, number checking, template router, rate limits and the AI tool loop
(with a fake client, so no API key or network is needed)."""
from types import SimpleNamespace as NS

import pytest

from ctui import assistant as A
from ctui import data as D


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch):
    """These tests drive the Claude path with fake clients; a key in the shell must not reroute them."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


# ------------------------------------------------------------------ tools
@pytest.mark.parametrize("regime", [0, 1])
def test_every_tool_runs_and_returns_json(regime):
    import json
    args = {"simulate_change": {"changes": [{"variable": "load", "pct": -10}]},
            "find_smallest_fix": {"target_cut_pct": 50}}
    for name in A.TOOL_NAMES:
        out = A.run_tool(name, args.get(name, {}), regime)
        assert "error" not in out, (name, out)
        json.dumps(out)  # must serialise for the API


def test_tool_numbers_match_the_twin():
    """The fix tool reports exactly what the Diagnosis page computes."""
    out = A.run_tool("find_smallest_fix", {}, 0)
    rec = D.cached_fix(0, 50)
    best = next(r for r in rec if r["fix"])
    assert out["best"]["variable"] == best["variable"]
    assert out["best"]["pct"] == best["fix"]["pct"]
    assert out["best"]["risk_after_pct"] == round(100 * best["fix"]["p_fail_after"], 2)
    lo, hi = out["best"]["relative_cut_90pct_range"]
    assert lo <= out["best"]["relative_cut_pct"] <= hi + 5


def test_decoy_has_no_effect_and_no_path():
    out = A.run_tool("get_causes", {}, 0)
    dec = next(r for r in out["levers"] if r["role"] == "decoy")
    assert dec["variable"] == "fan_current"
    assert abs(dec["risk_change_if_raised_10pct_pts"]) < 0.5
    assert not dec["has_causal_path_to_failure"]
    assert "fan_current" not in out["direct_causes_found_by_discovery"]


def test_simulate_change_direction_and_validation():
    down = A.run_tool("simulate_change", {"changes": [{"variable": "load", "pct": -10}]}, 0)
    up = A.run_tool("simulate_change", {"changes": [{"variable": "load", "pct": 10}]}, 0)
    assert down["risk_after_pct"] < down["risk_before_pct"] < up["risk_after_pct"]
    assert "relative_cut_90pct_range" in down
    for bad in ({"changes": [{"variable": "load", "pct": 80}]},
                {"changes": [{"variable": "ambient_temp", "pct": 5}]},
                {"changes": []}, {"changes": [{"variable": "load"}]}):
        assert "error" in A.run_tool("simulate_change", bad, 0), bad
    assert "error" in A.run_tool("no_such_tool", {}, 0)


def test_fix_target_is_clamped():
    assert A.run_tool("find_smallest_fix", {"target_cut_pct": 500}, 0)["target_cut_pct"] == 90
    assert A.run_tool("find_smallest_fix", {"target_cut_pct": -3}, 0)["target_cut_pct"] == 10


# ------------------------------------------------------------------ number checking
def test_check_numbers_accepts_rounding_and_percent_conversion():
    trace = [{"output": {"risk": 18.94, "cut": 0.5066, "label": "75 → 67.5%", "n": 2000}}]
    n, bad = A.check_numbers("Risk 18.9% (about 19%), a 51% cut; 75 → 67.5%, 2,000 steps.", trace)
    assert bad == [] and n == 6


def test_check_numbers_flags_invented_numbers():
    trace = [{"output": {"risk": 18.94}}]
    n, bad = A.check_numbers("Risk is 18.9% and will fall to 7.3% if you act.", trace)
    assert bad == ["7.3"]
    # a number in the question is allowed (the user said it)
    assert A.check_numbers("Cutting 12% gives 18.9%.", trace, "what if I cut 12%")[1] == []


# ------------------------------------------------------------------ template router
@pytest.mark.parametrize("q,tool", [
    ("What if I cut load by 10%?", "simulate_change"),
    ("what happens if spindle speed goes up 5%", "simulate_change"),
    ("What is the smallest fix?", "find_smallest_fix"),
    ("How do I get a 70% cut?", "find_smallest_fix"),
    ("Does fan current matter?", "get_causes"),
    ("Has the machine's behaviour changed?", "get_drift_status"),
    ("Can I trust this?", "get_next_experiment"),
    ("Why did the last failure happen?", "explain_recent_failure"),
    ("hello", "get_risk_overview"),
])
def test_router(q, tool):
    assert tool in [t for t, _ in A.route(q)]


def test_parse_change_signs():
    assert A.parse_change("What if I cut load by 10%?") == [{"variable": "load", "pct": -10.0}]
    assert A.parse_change("raise coolant flow by 15%") == [{"variable": "coolant_flow", "pct": 15.0}]
    assert A.parse_change("spindle speed -5%") == [{"variable": "spindle_speed", "pct": -5.0}]
    two = A.parse_change("raise coolant by 15% and cut spindle speed by 5%")
    assert two == [{"variable": "coolant_flow", "pct": 15.0}, {"variable": "spindle_speed", "pct": -5.0}]


@pytest.mark.parametrize("q", A.SUGGESTIONS + ["How do I get a 70% cut?", "Can I trust this?", "hello",
                                               "What if I cut load by 80%?"])
@pytest.mark.parametrize("regime", [0, 1])
def test_template_answers_only_use_tool_numbers(q, regime):
    a = A.template_answer(q, regime)
    assert a.mode == "template" and a.text and a.trace
    assert a.unverified == [], (q, a.text, a.unverified)


def test_out_of_range_what_if_is_refused_in_words():
    a = A.template_answer("What if I cut load by 80%?", 0)
    assert "can't" in a.text and "30" in a.text


# ------------------------------------------------------------------ limits
def test_rate_limiter_hourly_and_daily():
    t = [0.0]
    rl = A.RateLimiter(hourly=2, daily=3, clock=lambda: t[0])
    assert rl.try_acquire() is None and rl.try_acquire() is None
    assert "hourly" in rl.try_acquire()
    t[0] = 3601
    assert rl.try_acquire() is None
    t[0] = 3700
    assert "daily" in rl.try_acquire()
    t[0] = 86400 + 10
    assert rl.try_acquire() is None


def test_session_gate():
    assert A.session_gate({}, now=100.0) is None
    assert "too fast" in A.session_gate({"ask_ai_last": 99.0}, now=100.0)
    assert "session" in A.session_gate({"ask_ai_count": A.SESSION_LIMIT}, now=100.0)


# ------------------------------------------------------------------ AI loop with a fake client
class FakeClient:
    """Replays scripted responses and records every request."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        return self.script.pop(0)


def _tool_use(name, inp, id_="tu_1"):
    return NS(type="tool_use", name=name, input=inp, id=id_)


def _text(t):
    return NS(type="text", text=t)


def test_ai_loop_calls_twin_tools_and_checks_numbers(monkeypatch):
    fix = A.run_tool("find_smallest_fix", {}, 0)["best"]
    client = FakeClient([
        NS(stop_reason="tool_use", content=[_tool_use("find_smallest_fix", {"target_cut_pct": 50})]),
        NS(stop_reason="end_turn", content=[_text(
            f"**Reduce load by {abs(fix['pct']):.1f}%**: risk {fix['risk_before_pct']:.1f}% → "
            f"{fix['risk_after_pct']:.1f}%.")]),
    ])
    calls = []
    a = A.ai_answer("What should I do?", 0, client=client, on_tool=lambda n, i: calls.append(n))
    assert a.mode == "ai" and calls == ["find_smallest_fix"]
    assert a.trace[0]["output"]["best"]["variable"] == "load"
    assert a.unverified == [] and a.checked >= 3
    req = client.requests[0]
    assert req["model"] == A.MODEL and req["tools"] == A.TOOLS and req["output_config"]["effort"] == "low"
    # the tool result went back to the model as JSON tied to the tool_use id
    tr = client.requests[1]["messages"][-1]["content"][0]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == "tu_1" and "load" in tr["content"]


def test_ai_answer_flags_a_hallucinated_number():
    client = FakeClient([
        NS(stop_reason="tool_use", content=[_tool_use("get_risk_overview", {})]),
        NS(stop_reason="end_turn", content=[_text("Risk is 42.7% per step.")]),
    ])
    a = A.ai_answer("risk?", 0, client=client)
    assert a.unverified == ["42.7"]


def test_ai_tool_errors_go_back_to_the_model():
    client = FakeClient([
        NS(stop_reason="tool_use", content=[_tool_use("simulate_change",
                                                      {"changes": [{"variable": "load", "pct": 90}]})]),
        NS(stop_reason="end_turn", content=[_text("That change is outside what the twin trusts.")]),
    ])
    A.ai_answer("cut load 90%", 0, client=client)
    tr = client.requests[1]["messages"][-1]["content"][0]
    assert tr.get("is_error") is True


def test_ai_tool_rounds_are_capped():
    loop = [NS(stop_reason="tool_use", content=[_tool_use("get_risk_overview", {})])] * (A.MAX_TOOL_ROUNDS + 2)
    with pytest.raises(RuntimeError):
        A.ai_answer("loop", 0, client=FakeClient(loop))


def test_answer_falls_back_without_key_and_on_errors(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    a = A.answer("What is the smallest fix?", 0, {}, A.RateLimiter())
    assert a.mode == "template" and a.note == "" and a.unverified == []

    class Boom:
        beta = NS(messages=NS(create=lambda **kw: (_ for _ in ()).throw(ConnectionError("down"))))
    state = {}
    a = A.answer("What is the smallest fix?", 0, state, A.RateLimiter(), client=Boom())
    assert a.mode == "template" and "failed" in a.note and state["ask_ai_count"] == 1


def test_answer_limits_and_cache():
    script = [NS(stop_reason="tool_use", content=[_tool_use("get_risk_overview", {})]),
              NS(stop_reason="end_turn", content=[_text("Fine.")])]
    client, cache, state = FakeClient(script), {}, {}
    a1 = A.answer("Status?", 0, state, A.RateLimiter(), client=client, cache=cache)
    state["ask_ai_last"] = 0.0
    a2 = A.answer("status?", 0, state, A.RateLimiter(), client=client, cache=cache)  # served from cache
    assert a1.mode == a2.mode == "ai" and a2.text == "Fine." and len(client.requests) == 2
    # limiter exhausted -> template, and no API request
    rl = A.RateLimiter(hourly=0)
    a3 = A.answer("Something new?", 0, {}, rl, client=client)
    assert a3.mode == "template" and "hourly" in a3.note and len(client.requests) == 2


def test_long_questions_are_trimmed(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    a = A.answer("why " * 500, 0, {}, A.RateLimiter())
    assert a.mode == "template"


def test_real_sdk_request_shape_with_mock_http():
    """Run the loop through the real Anthropic SDK against a mocked HTTP server, so the request
    body and the response parsing are what the live API will see (no key or network needed)."""
    import json

    import anthropic
    import httpx2

    bodies = []
    replies = [
        {"id": "msg_1", "type": "message", "role": "assistant", "model": A.MODEL, "stop_reason": "tool_use",
         "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5},
         "content": [{"type": "thinking", "thinking": "", "signature": "sig"},
                     {"type": "tool_use", "id": "toolu_1", "name": "get_risk_overview", "input": {}}]},
        {"id": "msg_2", "type": "message", "role": "assistant", "model": A.MODEL, "stop_reason": "end_turn",
         "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5},
         "content": [{"type": "text", "text": "Risk is 18.9% per step."}]},
    ]

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx2.Response(200, json=replies[len(bodies) - 1])

    client = anthropic.Anthropic(api_key="test", base_url="https://api.example.test", max_retries=0,
                                 http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    a = A.ai_answer("What is the risk?", 0, client=client)
    assert a.mode == "ai" and a.unverified == [] and a.trace[0]["tool"] == "get_risk_overview"
    b0, b1 = bodies
    assert b0["model"] == A.MODEL and b0["fallbacks"] == "default" and b0["output_config"] == {"effort": "low"}
    assert "thinking" not in b0 and "tool_choice" not in b0  # Opus 5.5: thinking is always on, no forced tools
    assert [t["name"] for t in b0["tools"]] == A.TOOL_NAMES
    # turn 2 replays the assistant content unchanged (thinking block included), then the tool result
    assert b1["messages"][1]["content"][0]["type"] == "thinking"
    assert b1["messages"][2]["content"][0]["tool_use_id"] == "toolu_1"


def test_ask_button_on_every_page():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[1]
    at = AppTest.from_file(str(root / "app.py"), default_timeout=180).run()
    for page in sorted(p.relative_to(root).as_posix() for p in (root / "views").glob("*.py")):
        at.switch_page(page).run()
        assert not at.exception, page
        assert at.button(key="ask_fab").label == "Twin Analyst", page


# ---- break-it pass 3 (4 Dec): template router mis-answers
@pytest.mark.parametrize("q,want", [
    ("What if I cut load by 10% and coolant by 20%?", [("load", -10.0), ("coolant_flow", -20.0)]),
    ("what if I cut load by 10% and coolant by 20% and speed by 30%",
     [("load", -10.0), ("coolant_flow", -20.0), ("spindle_speed", -30.0)]),
    ("what if I cut load by 10% and raise coolant by 5%?", [("load", -10.0), ("coolant_flow", 5.0)]),
    ("what if coolant flow down 10% and load up 5%", [("coolant_flow", -10.0), ("load", 5.0)]),
    ("what if speed is lowered by 4%", [("spindle_speed", -4.0)]),
    ("What if I raise coolant by 10%?", [("coolant_flow", 10.0)]),
    ("What if load +5%?", [("load", 5.0)]),
])
def test_parse_change_carries_direction_across_clauses(q, want):
    assert [(c["variable"], c["pct"]) for c in A.parse_change(q)] == want


@pytest.mark.parametrize("q", ["What if I cut ambient temperature by 10%?", "what if ambient goes up 5%"])
def test_ambient_what_if_says_it_is_not_a_setpoint(q):
    a = A.template_answer(q, 0)
    assert a.text.startswith("Ambient temperature is set from outside")
    assert [t["tool"] for t in a.trace] == ["get_causes"]
    assert not a.unverified
