"""Twin Analyst on Google Gemini: provider order, the function-calling loop, the fallback model,
and graceful fallback to templates. Fake clients and a mocked HTTP server, so no key or network."""
import json

import pytest
from google.genai import errors, types

from ctui import assistant as A


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def _resp(*parts, finish="STOP"):
    return types.GenerateContentResponse.model_validate(
        {"candidates": [{"content": {"role": "model", "parts": list(parts)}, "finish_reason": finish}]})


def _call(name, args=None, id_="fc_1"):
    return {"function_call": {"name": name, "args": args or {}, "id": id_}, "thought_signature": "c2ln"}


def _text(t):
    return {"text": t}


class FakeGemini:
    """Mimics client.models.generate_content; each script item is a response or an exception."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        outer = self

        class Models:
            def generate_content(self, model, contents, config):
                outer.requests.append({"model": model, "contents": list(contents), "config": config})
                item = outer.script.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item
        self.models = Models()


def _api_error(code):
    return errors.ClientError(code, {"error": {"code": code, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})


# ------------------------------------------------------------------ provider order
def test_provider_order(monkeypatch):
    assert A.provider() is None and A.api_key() is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    assert A.provider() == "anthropic" and A.api_key() == "a-key" and A.provider_label() == "Claude"
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    assert A.provider() == "gemini" and A.api_key() == "g-key" and A.provider_label() == "Gemini"
    assert A.active_model() == A.GEMINI_MODEL
    monkeypatch.setenv("GEMINI_API_KEY", "   ")  # blank counts as unset
    assert A.provider() == "anthropic"


def test_no_key_means_template_and_no_client_built(monkeypatch):
    monkeypatch.setattr(A, "_gemini_client", lambda k: pytest.fail("no client without a key"))
    a = A.answer("What is the smallest fix?", 0, {}, A.RateLimiter())
    assert a.mode == "template" and a.note == ""


def test_gemini_key_routes_to_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    fake = FakeGemini([_resp(_call("get_risk_overview")), _resp(_text("Here is the risk."))])
    monkeypatch.setattr(A, "_gemini_client", lambda k: fake if k == "g-key" else pytest.fail(k))
    monkeypatch.setattr(A, "_client", lambda k: pytest.fail("Claude must not be called when Gemini is set"))
    a = A.answer("Status?", 0, {}, A.RateLimiter())
    assert a.mode == "ai" and a.model == A.GEMINI_MODEL and a.trace[0]["tool"] == "get_risk_overview"


# ------------------------------------------------------------------ tool schemas
def test_tool_declarations_cover_all_tools():
    decl = A.gemini_tools()[0].function_declarations
    assert [d.name for d in decl] == A.TOOL_NAMES
    assert "additionalProperties" not in json.dumps([d.parameters_json_schema for d in decl])
    sim = next(d for d in decl if d.name == "simulate_change").parameters_json_schema
    assert sim["properties"]["changes"]["items"]["properties"]["variable"]["enum"] == [
        "load", "coolant_flow", "spindle_speed", "fan_current"]
    assert A.TOOLS[2]["input_schema"]["additionalProperties"] is False  # Claude schemas untouched


# ------------------------------------------------------------------ the loop
def test_gemini_loop_calls_twin_tools_and_checks_numbers():
    fix = A.run_tool("find_smallest_fix", {}, 0)["best"]
    fake = FakeGemini([
        _resp(_call("find_smallest_fix", {"target_cut_pct": 50.0})),
        _resp(_text(f"**Reduce load by {abs(fix['pct']):.1f}%**: risk {fix['risk_before_pct']:.1f}% → "
                    f"{fix['risk_after_pct']:.1f}%.")),
    ])
    calls = []
    a = A.gemini_answer("What should I do?", 0, client=fake, on_tool=lambda n, i: calls.append(n))
    assert a.mode == "ai" and calls == ["find_smallest_fix"] and a.model == A.GEMINI_MODEL
    assert a.trace[0]["output"]["best"]["variable"] == "load"
    assert a.unverified == [] and a.checked >= 3
    cfg = fake.requests[0]["config"]
    assert cfg.system_instruction == A.SYSTEM and cfg.automatic_function_calling.disable is True
    # turn 2: the model turn is replayed unchanged (thought signature kept), then the tool result by id
    c = fake.requests[1]["contents"]
    assert c[-2].role == "model" and c[-2].parts[0].thought_signature == b"sig"
    fr = c[-1].parts[0].function_response
    assert fr.name == "find_smallest_fix" and fr.id == "fc_1" and fr.response["best"]["variable"] == "load"
    json.dumps(a.to_dict())  # cacheable / storable in session state


def test_gemini_flags_a_hallucinated_number():
    fake = FakeGemini([_resp(_call("get_risk_overview")), _resp(_text("Risk is 42.7% per step."))])
    assert A.gemini_answer("risk?", 0, client=fake).unverified == ["42.7"]


def test_gemini_tool_errors_go_back_to_the_model():
    fake = FakeGemini([_resp(_call("simulate_change", {"changes": [{"variable": "load", "pct": 90}]})),
                       _resp(_text("That change is outside what the twin trusts."))])
    A.gemini_answer("cut load 90%", 0, client=fake)
    assert "error" in fake.requests[1]["contents"][-1].parts[0].function_response.response


def test_gemini_caps_tools_per_turn_and_rounds():
    many = _resp(*[_call("get_risk_overview", id_=f"fc_{i}") for i in range(6)])
    fake = FakeGemini([many, _resp(_text("Done."))])
    a = A.gemini_answer("x", 0, client=fake)
    parts = fake.requests[1]["contents"][-1].parts
    assert len(a.trace) == 4 and len(parts) == 6 and "skipped" in parts[5].function_response.response["error"]
    loop = [_resp(_call("get_risk_overview"))] * (A.MAX_TOOL_ROUNDS + 2)
    with pytest.raises(RuntimeError):
        A.gemini_answer("loop", 0, client=FakeGemini(loop), models=["m"])


def test_gemini_empty_or_blocked_answer_raises():
    with pytest.raises(RuntimeError, match="SAFETY"):
        A.gemini_answer("x", 0, client=FakeGemini([_resp(finish="SAFETY")]), models=["m"])


def test_gemini_history_is_sent_as_turns():
    fake = FakeGemini([_resp(_text("Ok."))])
    A.gemini_answer("and now?", 1, history=[{"q": "first", "a": "answer one"}], client=fake)
    c = fake.requests[0]["contents"]
    assert [x.role for x in c] == ["user", "model", "user"] and c[1].parts[0].text == "answer one"
    assert "[Selected regime:" in c[2].parts[0].text


# ------------------------------------------------------------------ fallbacks
@pytest.mark.parametrize("exc", [_api_error(429), errors.ServerError(503, {"error": {"code": 503}}),
                                 TimeoutError("slow")])
def test_rate_limit_or_overload_tries_the_fallback_model(exc):
    fake = FakeGemini([exc, _resp(_text("From the lite model."))])
    a = A.gemini_answer("x", 0, client=fake)
    assert [r["model"] for r in fake.requests] == [A.GEMINI_MODEL, A.GEMINI_FALLBACK_MODEL]
    assert a.model == A.GEMINI_FALLBACK_MODEL


def test_bad_request_does_not_try_the_fallback():
    fake = FakeGemini([_api_error(400)])
    with pytest.raises(errors.ClientError):
        A.gemini_answer("x", 0, client=fake)
    assert len(fake.requests) == 1


def test_both_models_rate_limited_falls_back_to_template(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    fake = FakeGemini([_api_error(429), _api_error(429)])
    monkeypatch.setattr(A, "_gemini_client", lambda k: fake)
    state = {}
    a = A.answer("What is the smallest fix?", 0, state, A.RateLimiter())
    assert a.mode == "template" and "free quota" in a.note and a.unverified == []
    assert state["ask_ai_count"] == 1 and len(fake.requests) == 2


def test_timeout_falls_back_to_template(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    import httpx2 as httpx
    fake = FakeGemini([httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")])
    monkeypatch.setattr(A, "_gemini_client", lambda k: fake)
    a = A.answer("What is the smallest fix?", 0, {}, A.RateLimiter())
    assert a.mode == "template" and "took too long" in a.note


def test_cache_key_includes_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    fake = FakeGemini([_resp(_text("Gemini says hi."))])
    monkeypatch.setattr(A, "_gemini_client", lambda k: fake)
    cache, state = {}, {}
    A.answer("Status?", 0, state, A.RateLimiter(), cache=cache)
    assert list(cache)[0][2:] == ("gemini", A.GEMINI_MODEL)
    state["ask_ai_last"] = 0.0
    assert A.answer("status?", 0, state, A.RateLimiter(), cache=cache).text == "Gemini says hi."
    assert len(fake.requests) == 1


# ------------------------------------------------------------------ the real SDK over mocked HTTP
def test_real_sdk_request_shape_with_mock_http():
    """Runs the loop through the real google-genai client against a mocked HTTP server, so the
    request body and response parsing match what the live API sees (no key or network)."""
    import httpx2 as httpx
    from google import genai

    bodies, urls = [], []
    replies = [
        {"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "get_risk_overview", "args": {}}, "thoughtSignature": "c2ln"}]},
            "finishReason": "STOP"}]},
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "Risk is 18.9% per step."}]},
                         "finishReason": "STOP"}]},
    ]

    def handler(req):
        urls.append(str(req.url))
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json=replies[len(bodies) - 1])

    client = genai.Client(api_key="test", http_options=types.HttpOptions(
        base_url="https://gemini.example.test", httpx_client=httpx.Client(transport=httpx.MockTransport(handler))))
    a = A.gemini_answer("What is the risk?", 0, client=client, models=[A.GEMINI_MODEL])
    assert a.mode == "ai" and a.trace[0]["tool"] == "get_risk_overview"
    assert f"models/{A.GEMINI_MODEL}:generateContent" in urls[0]
    b0, b1 = bodies
    assert [d["name"] for d in b0["tools"][0]["functionDeclarations"]] == A.TOOL_NAMES
    assert b0["systemInstruction"]["parts"][0]["text"] == A.SYSTEM
    assert "automaticFunctionCalling" not in json.dumps(b0)  # client-side setting, never sent
    if A.GEMINI_MODEL.startswith("gemini-3"):
        tc = b0["generationConfig"]["thinkingConfig"]  # this SDK version sends the snake_case name
        assert (tc.get("thinkingLevel") or tc.get("thinking_level")) == "LOW"
    # turn 2: model turn replayed with its thought signature, then the tool result
    assert b1["contents"][1]["parts"][0]["thoughtSignature"] == "c2ln"
    assert b1["contents"][2]["parts"][0]["functionResponse"]["name"] == "get_risk_overview"
    assert b1["contents"][2]["parts"][0]["functionResponse"]["response"]["data"] == "simulated machine"
