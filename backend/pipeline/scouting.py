"""AI scouting report for one processed recording.

The model returns the six report sections as strict JSON (Structured Outputs),
which is validated and rendered into the numbered-section text that
matches.scouting_report has always stored ("1) Match Snapshot\\n..."), so every
stored report — old or new — has the same shape and the recording page needs no
change. Model and limits come from ScoutingModelConfig in
backend/pipeline/config.py; nothing else in the codebase names a model. If the
primary model gives no report, the configured fallback model is asked once.

generate_scouting_report() never raises: on any failure it returns None and the
recording page shows its explicit "no report" state.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any

from backend.pipeline.config import ScoutingModelConfig

# (JSON field, heading rendered into matches.scouting_report). The headings are
# what the recording page's parser keys on; keep them stable.
SECTIONS: tuple[tuple[str, str], ...] = (
    ("match_snapshot", "Match Snapshot"),
    ("positioning_tendencies", "Positioning Tendencies"),
    ("error_patterns", "Error Patterns"),
    ("strengths", "Strengths"),
    ("areas_to_improve", "Areas to Improve"),
    ("one_line_adjustment", "One-Line Coaching Adjustment"),
)

REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [key for key, _ in SECTIONS],
    "properties": {
        "match_snapshot": {"type": "string", "description": "What the recording shows overall."},
        "positioning_tendencies": {"type": "string", "description": "Where the player stands, from the positioning data."},
        "error_patterns": {"type": "string", "description": "How and where the player lost points or missed."},
        "strengths": {"type": "string", "description": "What is working, stated as observations backed by the data."},
        "areas_to_improve": {"type": "string", "description": "What to work on, with a drill or adjustment."},
        "one_line_adjustment": {"type": "string", "description": "One imperative sentence under 15 words."},
    },
}

# Static, so it is identical across requests. The whole prompt (~700 tokens) is
# below the 1,024-token prompt-caching minimum, so every request is billed at
# the uncached input rate.
INSTRUCTIONS = """You are an assistant coach on a college tennis team writing notes for the head coach after watching one recording of one player. The player is the one closer to the camera (near side, P1).

Write under 220 words in total across all six fields. Address the player as "you".
Voice: a coach talking courtside, not an analyst writing a report. Plain words. Short sentences mixed with a few longer ones.

Rules:
- Use ONLY the numbers in the recording data. Never invent or compute a statistic, percentage, or count. Cite each number at most once; do not restate it in another field.
- Call it a recording, never a match. A 2-minute clip is not a match.
- Never estimate a stat shown as N/A. Where a field depends on one, say it was not measured; do not list the other N/A stats. If the sample is under 5 rallies or under 10 shots, say the sample is small instead of drawing a conclusion from it.
- If there is a DATA CHECKS section, say in one plain sentence in match_snapshot which counts disagree, and draw no conclusions from the counts it calls unreliable or uncertain.
- No praise words and no evaluation adverbs: never write remarkable, impressive, excellent, strong, solid, showcasing, demonstrating, notably, effectively, consistently, significantly.
- No consulting verbs: never write leverage, capitalize, enhance, optimize, focus on, consider, aim to, strive.
- No "this suggests" or "this indicates". State the observation, then the drill or the adjustment.
- No em dashes. No bullet points. No bold. No headings inside a field.
- Do NOT mention AI, models, cameras, or homography.
- Each field is one to three sentences of plain prose. one_line_adjustment is ONE imperative sentence under 15 words a coach could say between points."""

STROKES = ("forehand", "backhand", "serve")
NET_Y = 39  # court units; far half is y < NET_Y
CENTER_X = 13.5


class InvalidReport(ValueError):
    """The model's output could not be turned into a six-section report."""


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _count(value: Any) -> int:
    number = _finite(value)
    return int(number) if number is not None and number >= 0 else 0


def _pct(value: Any) -> str:
    number = _finite(value)
    return f"{round(number, 1):g}%" if number is not None and 0 <= number <= 100 else "N/A"


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _data_checks(stats: dict, rally_total: int, strokes: int, p1_shots: int) -> tuple[bool, list[str]]:
    """Counts that measure the same thing but disagree (known computer-vision
    issues: pose strokes far above the ball-tracked shots, two rally counters),
    so the report says so instead of citing them as facts. Returns whether the
    stroke counts, and the swing-based rally lengths, are unreliable."""
    checks = []
    shots_tracked = p1_shots > 0 or _finite(stats.get("shot_count")) is not None
    strokes_unreliable = shots_tracked and strokes > 2 * p1_shots and strokes - p1_shots >= 3
    if strokes_unreliable:
        checks.append(f"Your stroke count ({strokes}) is more than double your tracked shots ({p1_shots}), "
                      "so stroke counts and rally lengths are unreliable and are left out above.")
    legacy_rallies = _finite(stats.get("rally_count"))
    if rally_total and legacy_rallies is not None and _count(legacy_rallies) != rally_total:
        checks.append(f"Two rally counters disagree ({rally_total} and {_count(legacy_rallies)} rallies), "
                      "so the rally total is uncertain.")
    return strokes_unreliable, checks


def build_report_input(
    stats: dict | None,
    fps: Any,
    num_frames: Any,
    position_summary: dict | None = None,
    net_approach_summary: dict | None = None,
    error_summary: dict | None = None,
    rally_summary: dict | None = None,
    shots: list | None = None,
) -> str:
    """The recording data the model may cite. Every number the report is
    allowed to use appears here; missing or invalid values render as N/A
    rather than as a misleading 0."""
    stats = _as_dict(stats)
    ps, na, es, rs = (_as_dict(x) for x in (position_summary, net_approach_summary, error_summary, rally_summary))

    fps_value, frames = _finite(fps), _finite(num_frames)
    if fps_value and fps_value > 0 and frames and frames > 0:
        seconds = round(frames / fps_value)
        duration = f"{seconds // 60}m {seconds % 60}s"
    else:
        duration = "N/A"

    handedness = stats.get("handedness") if stats.get("handedness") in ("left", "right") else "right"
    fh, bh, srv = (_count(stats.get(f"{s}_count")) for s in STROKES)

    per_total = {s: 0 for s in (*STROKES, "unknown")}
    per_out = dict(per_total)
    far_left = far_right = 0
    for shot in shots if isinstance(shots, list) else []:
        if not isinstance(shot, dict) or shot.get("player") != 1:
            continue
        stroke = shot.get("stroke") if shot.get("stroke") in per_total else "unknown"
        per_total[stroke] += 1
        landed_in = shot.get("in", True) is not False
        if not landed_in:
            per_out[stroke] += 1
        y, x = _finite(shot.get("court_y")), _finite(shot.get("court_x"))
        if landed_in and y is not None and y < NET_Y:
            if x is not None and x < CENTER_X:
                far_left += 1
            else:
                far_right += 1

    p1_total = sum(per_total.values())
    p1_in = p1_total - sum(per_out.values())
    accuracy = f"{round(p1_in / p1_total * 100)}%" if p1_total else "N/A"

    def error_rate(stroke: str) -> str:
        total = per_total[stroke]
        return f"{round(per_out[stroke] / total * 100)}%" if total else "N/A"

    rally_total = _count(rs.get("total"))
    strokes_unreliable, checks = _data_checks(stats, rally_total, fh + bh + srv, p1_total)
    if rally_total:
        rallies = str(rally_total)
        avg_length = _finite(rs.get("avg_length"))
        avg_length_str = f"{round(avg_length, 1):g} shots" if avg_length is not None else "N/A"
        if strokes_unreliable:
            avg_length_str = "unreliable (see data checks)"
        # 0.0 also means no rally had a winner (all clipped or unknown endings).
        undecided = "p1_wins" in rs and "p2_wins" in rs and not _count(rs["p1_wins"]) + _count(rs["p2_wins"])
        win_rate = "N/A" if undecided else _pct(rs.get("p1_win_rate"))
        reasons = _as_dict(rs.get("end_reasons"))
        end_reasons = ", ".join(f"{k.replace('_', ' ')} {_count(v)}" for k, v in reasons.items()) or "N/A"
    else:
        legacy = _count(stats.get("rally_count"))
        rallies = str(legacy) if legacy else "N/A"
        avg_length_str = win_rate = end_reasons = "N/A"

    approaches = _count(na.get("approaches"))
    net_line = (f"Net approaches: {approaches} | Win rate on approaches: "
                f"{_pct(na.get('win_pct')) if approaches else 'N/A'}") if na else "Net approaches: N/A"
    errors_line = (f"Errors (P1): total {_count(es.get('total'))}; long {_count(es.get('long'))}, "
                   f"wide {_count(es.get('wide'))}, net {_count(es.get('net_err'))}, "
                   f"missed returns {_count(es.get('missed_return'))}") if es else "Errors (P1): N/A"
    strokes_line = ("unreliable (see data checks)" if strokes_unreliable
                    else f"Forehand {fh}, Backhand {bh}, Serve {srv} (total {fh + bh + srv})")
    checks_block = "\n=== DATA CHECKS ===\n" + "\n".join(checks) + "\n" if checks else ""

    return (
        f"Player handedness: {handedness}.\n\n"
        "=== RECORDING DATA ===\n"
        f"Duration: {duration}\n"
        f"Total rallies: {rallies} | Avg rally length: {avg_length_str} | P1 rally win rate: {win_rate}\n"
        f"Rally end reasons: {end_reasons}\n\n"
        f"Strokes (near player): {strokes_line}\n"
        f"Your shot accuracy (P1 shots only): {accuracy} ({p1_in} of {p1_total} of your shots landed in)\n"
        f"{errors_line}\n"
        f"Error rate by stroke: forehand {error_rate('forehand')}, backhand {error_rate('backhand')}, "
        f"serve {error_rate('serve')}\n"
        f"Far-court placement (P1 in-bounds shots): left {far_left}, right {far_right}\n\n"
        "=== POSITIONING (near player, % of frames) ===\n"
        f"Inside baseline: {_pct(ps.get('inside_pct'))} | On baseline: {_pct(ps.get('on_pct'))} | "
        f"5-10 ft behind: {_pct(ps.get('behind_5_10_pct'))} | 10+ ft behind: {_pct(ps.get('behind_10_plus_pct'))}\n\n"
        "=== NET GAME ===\n"
        f"{net_line}\n"
        f"{checks_block}"
    )


_MARKDOWN = re.compile(r"(\*\*|__|`|^#+\s*|^\s*[-*•]\s+)", re.MULTILINE)


def _clean_section(text: Any) -> str:
    if not isinstance(text, str):
        raise InvalidReport("section is not a string")
    cleaned = _MARKDOWN.sub("", text)
    # The voice rules forbid dashes as punctuation; keep en dashes in ranges (5–10 ft).
    cleaned = re.sub(r"\s*—\s*|\s+–\s+", ", ", cleaned).replace("–", "-")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise InvalidReport("empty section")
    # The recording page treats a short line without sentence punctuation as a
    # heading (a cue like `Say "step in"` would vanish), so end on . ! or ?.
    if not re.search(r"[.!?][\"'”’)]*$", cleaned):
        cleaned += "."
    return cleaned


def parse_report(output_text: str) -> dict[str, str]:
    """Validate the model's JSON and return the six cleaned sections."""
    try:
        data = json.loads(output_text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise InvalidReport(f"not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidReport("not a JSON object")
    missing = [key for key, _ in SECTIONS if key not in data]
    if missing:
        raise InvalidReport(f"missing sections: {missing}")
    return {key: _clean_section(data[key]) for key, _ in SECTIONS}


def render_report(sections: dict[str, str]) -> str:
    """The stored format: numbered headings, one paragraph each."""
    return "\n\n".join(f"{i}) {heading}\n{sections[key]}" for i, (key, heading) in enumerate(SECTIONS, start=1))


_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def _canonical_number(token: str) -> str:
    return token.rstrip("0").rstrip(".") if "." in token else token


def numbers_not_in_input(report_text: str, report_input: str) -> list[str]:
    """Numbers the report cites that the recording data does not contain — a
    fabrication signal. The sample-size thresholds the instructions name (5
    rallies, 10 shots) are allowed."""
    allowed = {_canonical_number(n) for n in _NUMBER.findall(report_input)} | {"5", "10"}
    body = re.sub(r"^\d\) .*$", "", report_text, flags=re.MULTILINE)  # skip numbered headings
    return [n for n in _NUMBER.findall(body) if _canonical_number(n) not in allowed]


@dataclass
class ScoutingReportResult:
    text: str | None
    sections: dict[str, str] | None
    model: str
    reasoning_effort: str
    latency_s: float = 0.0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    attempts: int = 0
    error: str | None = None
    # The model id the API reports having served (may be a dated snapshot).
    response_model: str | None = None


def _usage(response: Any, result: ScoutingReportResult) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    result.input_tokens += getattr(usage, "input_tokens", 0) or 0
    result.output_tokens += getattr(usage, "output_tokens", 0) or 0
    in_details = getattr(usage, "input_tokens_details", None)
    out_details = getattr(usage, "output_tokens_details", None)
    result.cached_input_tokens += getattr(in_details, "cached_tokens", 0) or 0
    result.reasoning_tokens += getattr(out_details, "reasoning_tokens", 0) or 0


def _refusal(response: Any) -> str | None:
    """The model's refusal message, when it declined instead of filling the schema."""
    for item in getattr(response, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", None) == "refusal":
                return getattr(part, "refusal", None) or "no message"
    return None


def request_scouting_report(
    report_input: str,
    config: ScoutingModelConfig | None = None,
    client: Any = None,
) -> ScoutingReportResult:
    """Call the model and return a validated report, or the reason there is none."""
    import openai

    config = config or ScoutingModelConfig()
    result = ScoutingReportResult(text=None, sections=None, model=config.model,
                                  reasoning_effort=config.reasoning_effort)
    if client is None:
        client = openai.OpenAI(timeout=config.request_timeout_sec, max_retries=config.sdk_max_retries)

    params: dict[str, Any] = {
        "model": config.model,
        "instructions": INSTRUCTIONS,
        "input": report_input,
        "text": {"format": {"type": "json_schema", "name": "scouting_report",
                            "schema": REPORT_SCHEMA, "strict": True}},
        "max_output_tokens": config.max_output_tokens,
        # Athlete performance data: do not retain responses on OpenAI's side.
        "store": False,
    }
    if config.reasoning_effort:  # empty for models without reasoning support
        params["reasoning"] = {"effort": config.reasoning_effort}

    started = time.monotonic()
    for attempt in range(1, config.content_attempts + 1):
        result.attempts = attempt
        try:
            response = client.responses.create(**params)
        except (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError,
                openai.InternalServerError) as exc:
            # Already retried with backoff by the SDK; the service is unavailable.
            result.error = f"{type(exc).__name__}: {exc}"
            break
        except openai.APIStatusError as exc:
            # 400/401/403/404/422: configuration problem (e.g. retired model id,
            # unsupported parameter). Retrying cannot help.
            result.error = f"{type(exc).__name__} from {config.model}: {exc}"
            break
        _usage(response, result)
        result.response_model = getattr(response, "model", None)
        try:
            if getattr(response, "status", "completed") != "completed":
                details = getattr(response, "incomplete_details", None)
                raise InvalidReport(f"response {response.status}: {getattr(details, 'reason', details)}")
            refusal = _refusal(response)
            if refusal is not None:
                raise InvalidReport(f"refused: {refusal}")
            result.sections = parse_report(response.output_text)
            result.text = render_report(result.sections)
            result.error = None
            break
        except InvalidReport as exc:
            result.error = f"InvalidReport: {exc}"
    result.latency_s = time.monotonic() - started
    return result


def _ask(report_input: str, config: ScoutingModelConfig, client: Any) -> ScoutingReportResult:
    try:
        return request_scouting_report(report_input, config, client)
    except Exception as exc:  # unexpected; recorded so the other model can still answer
        return ScoutingReportResult(text=None, sections=None, model=config.model,
                                    reasoning_effort=config.reasoning_effort, error=f"{type(exc).__name__}: {exc}")


def request_with_fallback(
    report_input: str,
    config: ScoutingModelConfig | None = None,
    client: Any = None,
) -> list[ScoutingReportResult]:
    """Ask the primary model and, if it gives no report, the fallback model once.

    request_scouting_report gives up only after the SDK retries (timeouts,
    connection errors, 429, 5xx), after the re-ask for invalid output, or on an
    error retrying cannot fix (retired or inaccessible model, rejected
    parameter), so every failure it returns is one the fallback should handle.
    Returns one result per model asked; the last one is final.
    """
    import openai

    config = config or ScoutingModelConfig()
    if client is None:
        client = openai.OpenAI(timeout=config.request_timeout_sec, max_retries=config.sdk_max_retries)
    results = [_ask(report_input, config, client)]
    fallback = config.fallback()
    if results[0].text is None and fallback is not None:
        results.append(_ask(report_input, fallback, client))
    return results


def generate_scouting_report(
    stats: dict,
    fps: float,
    num_frames: int,
    position_summary: "dict | None" = None,
    net_approach_summary: "dict | None" = None,
    error_summary: "dict | None" = None,
    rally_summary: "dict | None" = None,
    shots: "list | None" = None,
    config: ScoutingModelConfig | None = None,
    client: Any = None,
) -> "str | None":
    """Pipeline entry point: a grounded six-section report, or None."""
    config = config or ScoutingModelConfig()
    try:
        report_input = build_report_input(stats, fps, num_frames, position_summary,
                                          net_approach_summary, error_summary, rally_summary, shots)
        results = request_with_fallback(report_input, config, client)
    except Exception as exc:  # never fail a processed recording over its report
        print(f"[SCOUTING] Report generation failed: {type(exc).__name__}: {exc}", flush=True)
        return None
    for result in results:
        print(
            f"[SCOUTING] model={result.model} effort={result.reasoning_effort} ok={result.text is not None} "
            f"served_by={result.response_model} attempts={result.attempts} latency={result.latency_s:.1f}s "
            f"tokens in={result.input_tokens} (cached {result.cached_input_tokens}) out={result.output_tokens} "
            f"(reasoning {result.reasoning_tokens})",
            flush=True,
        )
        if result.text is None:
            print(f"[SCOUTING] No report from {result.model}: {result.error}", flush=True)
    final = results[-1]
    if final.text is None:
        print("[SCOUTING] No report", flush=True)
        return None
    fallback_note = f" (fallback; {results[0].model} gave no report)" if len(results) > 1 else ""
    print(f"[SCOUTING] Report written by {final.model}{fallback_note}", flush=True)
    unexpected = numbers_not_in_input(final.text, report_input)
    if unexpected:
        print(f"[SCOUTING] Report cites numbers not in the data: {unexpected}", flush=True)
    return final.text
