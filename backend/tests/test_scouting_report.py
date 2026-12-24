"""Unit tests for backend/pipeline/scouting.py (no network; the OpenAI client is faked)."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from backend.pipeline import scouting
from backend.pipeline.config import DEFAULT_SCOUTING_FALLBACK_MODEL, DEFAULT_SCOUTING_MODEL, ScoutingModelConfig
from backend.pipeline.scouting import (
    InvalidReport,
    build_report_input,
    generate_scouting_report,
    numbers_not_in_input,
    parse_report,
    render_report,
    request_scouting_report,
    request_with_fallback,
)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "scouting_report_rendered.json").read_text())
SECTIONS = FIXTURE["sections"]

STATS = {"forehand_count": 22, "backhand_count": 10, "serve_count": 6, "rally_count": 12, "handedness": "left"}
SHOTS = (
    [{"player": 1, "stroke": "forehand", "in": True, "court_x": 5, "court_y": 20}] * 18
    + [{"player": 1, "stroke": "forehand", "in": False, "court_x": 5, "court_y": 20}] * 4
    + [{"player": 1, "stroke": "backhand", "in": False, "court_x": 20, "court_y": 10}] * 4
    + [{"player": 1, "stroke": "backhand", "in": True, "court_x": 20, "court_y": 10}] * 6
    + [{"player": 2, "stroke": "forehand", "in": False}] * 9
)
SUMMARIES = dict(
    position_summary={"inside_pct": 9, "on_pct": 21.5, "behind_5_10_pct": 61, "behind_10_plus_pct": 8.5},
    net_approach_summary={"approaches": 3, "win_pct": 66.7},
    error_summary={"total": 9, "long": 4, "wide": 3, "net_err": 1, "missed_return": 1},
    rally_summary={"total": 12, "avg_length": 4.25, "p1_win_rate": 58, "end_reasons": {"p1_error": 5, "p2_error": 7}},
)


# --- input building ---------------------------------------------------------


def test_input_contains_every_number_the_report_may_cite():
    text = build_report_input(STATS, 30, 15000, shots=SHOTS, **SUMMARIES)
    assert "Player handedness: left." in text
    assert "Duration: 8m 20s" in text
    assert "Total rallies: 12 | Avg rally length: 4.2 shots | P1 rally win rate: 58%" in text
    assert "Rally end reasons: p1 error 5, p2 error 7" in text
    assert "Forehand 22, Backhand 10, Serve 6 (total 38)" in text
    assert "Your shot accuracy (P1 shots only): 75% (24 of 32 of your shots landed in)" in text
    assert "Error rate by stroke: forehand 18%, backhand 40%, serve N/A" in text
    assert "Far-court placement (P1 in-bounds shots): left 18, right 6" in text
    assert "Inside baseline: 9% | On baseline: 21.5% | 5-10 ft behind: 61% | 10+ ft behind: 8.5%" in text
    assert "Net approaches: 3 | Win rate on approaches: 66.7%" in text
    assert "DATA CHECKS" not in text  # the counts agree


def test_win_rate_is_na_when_no_rally_had_a_winner():
    # build_rally_summary reports 0.0 when every rally was clipped by the
    # recording or ended for an unknown reason; the recording page hides the
    # rallies-won tile then, and the report must not read it as "won 0%".
    undecided = {"total": 1, "avg_length": 9, "p1_win_rate": 0.0, "p1_wins": 0, "p2_wins": 0,
                 "end_reasons": {"p1_winner": 1}}
    assert "P1 rally win rate: N/A" in build_report_input(STATS, 30, 900, rally_summary=undecided)
    lost_one = dict(undecided, p2_wins=1)
    assert "P1 rally win rate: 0%" in build_report_input(STATS, 30, 900, rally_summary=lost_one)


def test_counts_that_disagree_are_flagged_and_unreliable_ones_left_out():
    # Production pattern: pose strokes far above the ball-tracked shots, and the
    # legacy rally counter disagreeing with the rally state machine.
    stats = {"forehand_count": 42, "backhand_count": 13, "serve_count": 4, "rally_count": 3, "shot_count": 12}
    shots = [{"player": 1, "stroke": "forehand", "in": True}] * 6 + [{"player": 2, "in": True}] * 6
    rally = {"total": 2, "avg_length": 29.5, "p1_win_rate": 0.0, "p1_wins": 0, "p2_wins": 1}
    text = build_report_input(stats, 60, 2760, rally_summary=rally, shots=shots)
    assert "Strokes (near player): unreliable" in text and "Forehand 42" not in text
    assert "Avg rally length: unreliable" in text and "29.5" not in text
    checks = text.split("=== DATA CHECKS ===\n")[1]
    assert "stroke count (59) is more than double your tracked shots (6)" in checks
    assert "rally counters disagree (2 and 3 rallies)" in checks


def test_strokes_are_not_checked_without_ball_tracking():
    # Rows processed before shots were stored have no tracked shots to compare.
    text = build_report_input({"forehand_count": 31, "backhand_count": 17, "rally_count": 14}, 30, 18000, shots=[])
    assert "Forehand 31, Backhand 17" in text and "DATA CHECKS" not in text


def test_missing_data_renders_as_na_not_zero():
    # Rows processed before the coach-insight summaries existed, or a run whose
    # summaries failed: the model must see N/A and say the sample is small.
    text = build_report_input({}, None, None)
    assert "Duration: N/A" in text
    assert "Total rallies: N/A" in text
    assert "Your shot accuracy (P1 shots only): N/A (0 of 0" in text
    assert "Errors (P1): N/A" in text
    assert "Inside baseline: N/A" in text
    assert "Net approaches: N/A" in text


def test_zero_net_approaches_has_no_win_rate():
    text = build_report_input(STATS, 30, 900, net_approach_summary={"approaches": 0, "win_pct": 0})
    assert "Net approaches: 0 | Win rate on approaches: N/A" in text


def test_invalid_values_are_sanitized_instead_of_crashing():
    # The old builder raised TypeError on None counts (fh + bh + srv) and wrote
    # nonsense for NaN fps; every one of these used to lose the report.
    stats = {"forehand_count": None, "backhand_count": "7", "serve_count": -3, "handedness": "both"}
    shots = [None, "x", {"player": 1, "stroke": "lob", "court_x": "nan", "court_y": float("nan")}]
    text = build_report_input(stats, float("nan"), 900, position_summary={"inside_pct": 140},
                              rally_summary={"total": "abc"}, shots=shots)
    assert "Player handedness: right." in text
    assert "Duration: N/A" in text
    assert "Your stroke count (7) is more than double your tracked shots (1)" in text  # None, "7", -3 -> 0, 7, 0
    assert "Inside baseline: N/A" in text
    assert "(1 of 1 of your shots landed in)" in text


def test_large_recording_is_aggregated():
    shots = [{"player": 1, "stroke": "forehand", "in": i % 4 != 0, "court_x": 3, "court_y": 5}
             for i in range(20000)]
    text = build_report_input(STATS, 30, 30 * 60 * 90, shots=shots)
    assert "Duration: 90m 0s" in text
    assert "75% (15000 of 20000" in text
    assert len(text) < 2000  # the prompt does not grow with the shot list


# --- output validation and rendering ----------------------------------------


def test_render_matches_the_shared_fixture():
    assert render_report(SECTIONS) == FIXTURE["rendered"]


def test_parse_cleans_formatting_the_voice_rules_forbid():
    raw = dict(SECTIONS, strengths="**Your forehand** held up — it landed in on 18 of 22",
               positioning_tendencies="- You stood 5–10 ft back\n- mostly on the deuce side.")
    parsed = parse_report(json.dumps(raw))
    assert parsed["strengths"] == "Your forehand held up, it landed in on 18 of 22."
    assert parsed["positioning_tendencies"] == "You stood 5-10 ft back mostly on the deuce side."


def test_sections_ending_in_a_quote_still_end_a_sentence():
    # The recording page reads a short line without . ! or ? as a heading, so an
    # unpunctuated quoted cue would leave the coaching cue empty.
    parsed = parse_report(json.dumps(dict(SECTIONS, one_line_adjustment='Say "step in"',
                                          strengths='You called it "early."')))
    assert parsed["one_line_adjustment"] == 'Say "step in".'
    assert parsed["strengths"] == 'You called it "early."'


@pytest.mark.parametrize("bad", [
    "not json",
    json.dumps(["a", "list"]),
    json.dumps({k: v for k, v in SECTIONS.items() if k != "strengths"}),
    json.dumps(dict(SECTIONS, strengths="   ")),
    json.dumps(dict(SECTIONS, strengths=None)),
])
def test_parse_rejects_malformed_output(bad):
    with pytest.raises(InvalidReport):
        parse_report(bad)


def test_numbers_not_in_input_flags_fabricated_statistics():
    data = build_report_input(STATS, 30, 15000, shots=SHOTS, **SUMMARIES)
    honest = "1) Match Snapshot\nYou won 58% of 12 rallies; 61% of frames were 5-10 ft back. Fewer than 10 shots? No."
    assert numbers_not_in_input(honest, data) == []
    invented = "1) Match Snapshot\nYou hit 87% of first serves in and won 14 points at the net."
    assert numbers_not_in_input(invented, data) == ["87", "14"]
    assert numbers_not_in_input("4) Strengths\nAverage rally was 4.20 shots.", data) == []


# --- model call -------------------------------------------------------------


def _response(payload=None, status="completed", output_text=None, reason=None, output=None):
    return SimpleNamespace(
        model="served-snapshot",
        status=status,
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        output=output or [],
        output_text=json.dumps(payload) if output_text is None else output_text,
        usage=SimpleNamespace(input_tokens=700, output_tokens=380,
                              input_tokens_details=SimpleNamespace(cached_tokens=512),
                              output_tokens_details=SimpleNamespace(reasoning_tokens=64)),
    )


class FakeClient:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **params):
        self.calls.append(params)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


CONFIG = ScoutingModelConfig(model="test-model", reasoning_effort="low", content_attempts=2, fallback_model="")
FALLBACK = ScoutingModelConfig(model="primary-model", reasoning_effort="low", content_attempts=2,
                               fallback_model="fallback-model", fallback_reasoning_effort="none")
_REQUEST = httpx.Request("POST", "https://api.openai.com/v1/responses")


def _status_error(cls, code, message):
    return cls(message, response=httpx.Response(code, request=_REQUEST), body=None)


def test_request_uses_structured_outputs_and_no_sampling_params():
    client = FakeClient(_response(SECTIONS))
    result = request_scouting_report("data", CONFIG, client)
    assert result.text == FIXTURE["rendered"]
    params = client.calls[0]
    assert params["model"] == "test-model"
    assert params["reasoning"] == {"effort": "low"}
    assert params["text"]["format"]["type"] == "json_schema"
    assert params["text"]["format"]["strict"] is True
    assert params["store"] is False
    assert params["input"] == "data" and params["instructions"] == scouting.INSTRUCTIONS
    # GPT-6 models reject temperature unless effort is "none"; never send it.
    assert "temperature" not in params and "max_tokens" not in params
    assert (result.input_tokens, result.cached_input_tokens, result.output_tokens, result.reasoning_tokens) == (700, 512, 380, 64)
    assert result.response_model == "served-snapshot"


def test_incomplete_response_is_retried_once():
    client = FakeClient(_response(status="incomplete", output_text="{", reason="max_output_tokens"), _response(SECTIONS))
    result = request_scouting_report("data", CONFIG, client)
    assert result.text is not None and result.attempts == 2
    assert result.input_tokens == 1400  # both attempts are billed


def test_invalid_output_twice_gives_no_report():
    client = FakeClient(_response(output_text="I can't help with that."), _response(output_text="{}"))
    result = request_scouting_report("data", CONFIG, client)
    assert result.text is None and result.attempts == 2
    assert result.error.startswith("InvalidReport")


def test_refusal_is_reported_as_a_refusal():
    refusal = [SimpleNamespace(type="message", content=[SimpleNamespace(type="refusal", refusal="I can't help.")])]
    client = FakeClient(*[_response(output_text="", output=refusal)] * 2)
    result = request_scouting_report("data", CONFIG, client)
    assert result.text is None and result.attempts == 2
    assert result.error == "InvalidReport: refused: I can't help."


@pytest.mark.parametrize("exc", [
    _status_error(openai.RateLimitError, 429, "rate limited"),
    _status_error(openai.InternalServerError, 503, "overloaded"),
    openai.APITimeoutError(request=_REQUEST),
    openai.APIConnectionError(request=_REQUEST),
])
def test_unavailable_service_is_not_retried_again(exc):
    # The SDK already retried these with backoff (sdk_max_retries); a second
    # content attempt would only double the wait.
    client = FakeClient(exc)
    result = request_scouting_report("data", CONFIG, client)
    assert result.text is None and len(client.calls) == 1
    assert type(exc).__name__ in result.error


def test_retired_or_misconfigured_model_is_reported_clearly():
    client = FakeClient(_status_error(openai.NotFoundError, 404, "The model `gpt-4o-mini` has been deprecated"))
    result = request_scouting_report("data", CONFIG, client)
    assert result.text is None
    assert "NotFoundError from test-model" in result.error


def test_generate_returns_rendered_text_and_logs_usage(capsys):
    client = FakeClient(_response(SECTIONS))
    text = generate_scouting_report(STATS, 30, 15000, shots=SHOTS, config=CONFIG, client=client, **SUMMARIES)
    assert text == FIXTURE["rendered"]
    out = capsys.readouterr().out
    assert "model=test-model effort=low ok=True" in out
    assert "numbers not in the data" not in out  # every number in the fixture is in this data


def test_generate_logs_numbers_missing_from_the_data(capsys):
    client = FakeClient(_response(dict(SECTIONS, strengths="You made 87% of first serves.")))
    generate_scouting_report(STATS, 30, 15000, shots=SHOTS, config=CONFIG, client=client, **SUMMARIES)
    assert "Report cites numbers not in the data: ['87']" in capsys.readouterr().out


def test_generate_never_raises():
    class Exploding:
        responses = SimpleNamespace(create=lambda **_: (_ for _ in ()).throw(RuntimeError("boom")))
    assert generate_scouting_report(STATS, 30, 900, config=CONFIG, client=Exploding()) is None
    assert generate_scouting_report(STATS, 30, 900, config=CONFIG, client=FakeClient(_response(output_text="nope"),
                                                                                       _response(output_text="nope"))) is None


def test_model_is_configurable_without_code_changes(monkeypatch):
    for name in ("SCOUTING_REPORT_MODEL", "SCOUTING_REPORT_REASONING_EFFORT",
                 "SCOUTING_REPORT_FALLBACK_MODEL", "SCOUTING_REPORT_FALLBACK_REASONING_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    default = ScoutingModelConfig()
    assert default.model == DEFAULT_SCOUTING_MODEL
    assert default.fallback().model == DEFAULT_SCOUTING_FALLBACK_MODEL
    assert default.fallback().fallback() is None  # the fallback is asked once, never chained
    monkeypatch.setenv("SCOUTING_REPORT_MODEL", "gpt-next")
    monkeypatch.setenv("SCOUTING_REPORT_REASONING_EFFORT", "low")
    monkeypatch.setenv("SCOUTING_REPORT_FALLBACK_MODEL", "gpt-spare")
    monkeypatch.setenv("SCOUTING_REPORT_FALLBACK_REASONING_EFFORT", "minimal")
    config = ScoutingModelConfig()
    assert (config.model, config.reasoning_effort) == ("gpt-next", "low")
    assert (config.fallback().model, config.fallback().reasoning_effort) == ("gpt-spare", "minimal")
    monkeypatch.setenv("SCOUTING_REPORT_FALLBACK_MODEL", "")
    assert ScoutingModelConfig().fallback() is None


# --- fallback model ---------------------------------------------------------


def test_primary_success_does_not_ask_the_fallback(capsys):
    client = FakeClient(_response(SECTIONS))
    text = generate_scouting_report(STATS, 30, 15000, shots=SHOTS, config=FALLBACK, client=client, **SUMMARIES)
    assert text == FIXTURE["rendered"]
    assert [c["model"] for c in client.calls] == ["primary-model"]
    assert "Report written by primary-model\n" in capsys.readouterr().out


@pytest.mark.parametrize("exc", [
    _status_error(openai.NotFoundError, 404, "The model `primary-model` does not exist or you do not have access to it."),
    _status_error(openai.PermissionDeniedError, 403, "Project does not have access to model `primary-model`"),
    _status_error(openai.BadRequestError, 400, "Unsupported parameter: 'reasoning.effort'"),
])
def test_primary_config_error_falls_back_once(exc, capsys):
    client = FakeClient(exc, _response(SECTIONS))
    text = generate_scouting_report(STATS, 30, 15000, shots=SHOTS, config=FALLBACK, client=client, **SUMMARIES)
    assert text == FIXTURE["rendered"]
    assert [(c["model"], c["reasoning"]) for c in client.calls] == [
        ("primary-model", {"effort": "low"}), ("fallback-model", {"effort": "none"})]
    out = capsys.readouterr().out
    assert f"No report from primary-model: {type(exc).__name__} from primary-model" in out
    assert "Report written by fallback-model (fallback; primary-model gave no report)" in out


@pytest.mark.parametrize("exc", [
    _status_error(openai.InternalServerError, 503, "overloaded"),
    _status_error(openai.RateLimitError, 429, "rate limited"),
    openai.APITimeoutError(request=_REQUEST),
    openai.APIConnectionError(request=_REQUEST),
])
def test_primary_unavailable_after_sdk_retries_falls_back(exc):
    client = FakeClient(exc, _response(SECTIONS))
    primary, fallback = request_with_fallback("data", FALLBACK, client)
    assert primary.text is None and primary.error.startswith(type(exc).__name__)
    assert (fallback.model, fallback.text) == ("fallback-model", FIXTURE["rendered"])


def test_invalid_output_after_the_reask_falls_back():
    client = FakeClient(_response(output_text="nope"), _response(output_text="{}"), _response(SECTIONS))
    primary, fallback = request_with_fallback("data", FALLBACK, client)
    assert (primary.attempts, primary.text) == (2, None)
    assert (fallback.attempts, fallback.text) == (1, FIXTURE["rendered"])


def test_both_models_failing_gives_no_report_without_raising(capsys):
    client = FakeClient(_status_error(openai.NotFoundError, 404, "gone"), RuntimeError("boom"))
    assert generate_scouting_report(STATS, 30, 900, config=FALLBACK, client=client) is None
    out = capsys.readouterr().out
    assert "No report from primary-model: NotFoundError" in out
    assert "No report from fallback-model: RuntimeError: boom" in out


@pytest.mark.parametrize("fallback_model, fallback_effort", [("", "none"), ("primary-model", "low")])
def test_disabled_or_identical_fallback_is_not_asked(fallback_model, fallback_effort):
    config = replace(FALLBACK, fallback_model=fallback_model, fallback_reasoning_effort=fallback_effort)
    client = FakeClient(_status_error(openai.NotFoundError, 404, "gone"))
    results = request_with_fallback("data", config, client)
    assert len(results) == 1 and results[0].text is None
    assert len(client.calls) == 1
