"""Generate, check, and judge scouting reports for the model comparison.

Variants:
  legacy-gpt-4o-mini       the pre-migration call, unchanged: Chat Completions,
                           free-text prompt, max_tokens=500, temperature=0.3
  gpt-4o-mini-structured   the new prompt + Structured Outputs on the old model
                           (separates the effect of the format from the model)
  gpt-6-luna-none / -low   the replacement OpenAI lists for gpt-4o-mini
  gpt-6.1-terra-low        a 10x more expensive model, for a quality ceiling

Deterministic checks need no model. The pairwise judge (gpt-6.2-sol, blind,
order randomized) grades factual accuracy, completeness, readability, and depth
against the same recording data, ignoring style.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from backend.eval.scouting.legacy import LEGACY_MAX_TOKENS, LEGACY_MODEL, LEGACY_TEMPERATURE, legacy_prompt
from backend.pipeline.config import ScoutingModelConfig
from backend.pipeline.scouting import build_report_input, numbers_not_in_input, request_scouting_report

# USD per 1M tokens (input, cached input, output) from developers.openai.com, 2026-12-23.
PRICES = {
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
}
JUDGE_MODEL = "gpt-6.2-sol"


@dataclass(frozen=True)
class Variant:
    name: str
    model: str
    reasoning_effort: str = ""
    legacy: bool = False


VARIANTS = {v.name: v for v in (
    Variant("legacy-gpt-4o-mini", LEGACY_MODEL, legacy=True),
    Variant("gpt-4o-mini-structured", "gpt-4o-mini"),
    Variant("gpt-6-luna-none", "gpt-6-luna", "none"),
    Variant("gpt-6-luna-low", "gpt-6-luna", "low"),
    Variant("gpt-6.1-terra-low", "gpt-6.1-terra", "low"),
)}


def cost_usd(model: str, input_tokens: int, cached: int, output_tokens: int) -> float:
    price_in, price_cached, price_out = PRICES[model]
    return ((input_tokens - cached) * price_in + cached * price_cached + output_tokens * price_out) / 1e6


def generate(case: dict, variant: Variant, client: Any) -> dict:
    """One report for one case; never raises."""
    out: dict[str, Any] = {"case": case["id"], "variant": variant.name, "model": variant.model}
    if variant.legacy:
        try:
            prompt = legacy_prompt(**case["inputs"])
        except Exception as exc:  # the old builder crashed on some inputs
            return {**out, "text": None, "error": f"prompt build failed: {type(exc).__name__}: {exc}",
                    "latency_s": 0.0, "data": None}
        started = time.monotonic()
        try:
            resp = client.chat.completions.create(
                model=variant.model, messages=[{"role": "user", "content": prompt}],
                max_tokens=LEGACY_MAX_TOKENS, temperature=LEGACY_TEMPERATURE)
            usage = resp.usage
            cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
            out.update(text=resp.choices[0].message.content, error=None,
                       finish_reason=resp.choices[0].finish_reason,
                       input_tokens=usage.prompt_tokens, cached_input_tokens=cached,
                       output_tokens=usage.completion_tokens, reasoning_tokens=0)
        except Exception as exc:
            out.update(text=None, error=f"{type(exc).__name__}: {exc}")
        out.update(latency_s=time.monotonic() - started, data=prompt)
    else:
        data = build_report_input(**case["inputs"])
        result = request_scouting_report(data, ScoutingModelConfig(
            model=variant.model, reasoning_effort=variant.reasoning_effort), client)
        out.update(text=result.text, error=result.error, latency_s=result.latency_s, data=data,
                   attempts=result.attempts, input_tokens=result.input_tokens,
                   cached_input_tokens=result.cached_input_tokens, output_tokens=result.output_tokens,
                   reasoning_tokens=result.reasoning_tokens)
    if out.get("input_tokens") is not None:
        out["cost_usd"] = cost_usd(variant.model, out["input_tokens"], out.get("cached_input_tokens", 0),
                                   out["output_tokens"])
    return out


# --- deterministic checks -----------------------------------------------------

PRAISE = ("remarkable", "impressive", "excellent", "strong", "solid", "showcasing", "demonstrating",
          "notably", "effectively", "consistently", "significantly")
CONSULTING = ("leverage", "capitalize", "enhance", "optimize", "focus on", "consider", "aim to", "strive")
HEDGES = ("this suggests", "this indicates")
_HEADING = re.compile(r"^\s*(?:\*\*|#+\s*)?\d\)\s.*$", re.MULTILINE)
_PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:%|percent\b)")


def percentages_not_in_input(text: str, data: str) -> list[str]:
    """Percentages the report cites that the data does not give as a percentage,
    e.g. a count of 22 reported as "22%" (numbers_not_in_input accepts those)."""
    def canonical(n: str) -> str:
        return n.rstrip("0").rstrip(".") if "." in n else n
    allowed = {canonical(n) for n in _PERCENT.findall(data)}
    return [n for n in _PERCENT.findall(_HEADING.sub("", text)) if canonical(n) not in allowed]


def small_sample(case: dict) -> bool:
    inputs = case["inputs"]
    rallies = ((inputs.get("rally_summary") or {}).get("total")
               or (inputs.get("stats") or {}).get("rally_count") or 0)
    shots = [s for s in inputs.get("shots") or [] if isinstance(s, dict) and s.get("player") == 1]
    try:
        rallies = float(rallies)
    except (TypeError, ValueError):
        rallies = 0
    return rallies < 5 or len(shots) < 10


def check(text: str | None, data: str | None, case: dict) -> dict:
    """Rule compliance from the prompt; the frontend-parse check runs separately in Node."""
    if not text:
        return {"generated": False}
    body = _HEADING.sub("", text)
    lowered = body.lower()
    return {
        "generated": True,
        "words": len(re.findall(r"[A-Za-z']+|\d+(?:\.\d+)?", body)),
        "unsupported_numbers": numbers_not_in_input(text, data or ""),
        "unsupported_percentages": percentages_not_in_input(text, data or ""),
        "banned_phrases": [w for w in PRAISE + CONSULTING + HEDGES if re.search(rf"\b{w}\b", lowered)],
        "em_dash": "—" in text,
        "markdown": bool(re.search(r"\*\*|^\s*[-*•]\s", text, re.MULTILINE)),
        "says_match": bool(re.search(r"\bmatch(es)?\b", lowered)),
        "mentions_ai_or_camera": bool(re.search(r"\bAI\b|\bmodel\b|\bcamera\b|\bhomography\b", body)),
        "small_sample_required": small_sample(case),
        "small_sample_flagged": bool(re.search(r"small|limited|too few|not enough|short", lowered)),
    }


# --- pairwise judge -----------------------------------------------------------

JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["report_1", "report_2", "preferred"],
    "properties": {
        **{k: {"type": "object", "additionalProperties": False,
               "required": ["factual_accuracy", "completeness", "readability", "analytical_depth", "unsupported_claims"],
               "properties": {
                   "factual_accuracy": {"type": "integer"}, "completeness": {"type": "integer"},
                   "readability": {"type": "integer"}, "analytical_depth": {"type": "integer"},
                   "unsupported_claims": {"type": "array", "items": {"type": "string"}}}}
           for k in ("report_1", "report_2")},
        "preferred": {"type": "string", "enum": ["report_1", "report_2", "tie"]},
    },
}

JUDGE_INSTRUCTIONS = """You grade two scouting notes written for a college tennis head coach from the same recording data. The notes describe the near-side player.

Score each note from 1 (poor) to 5 (excellent):
- factual_accuracy: every number and claim is supported by the data and interpreted correctly (for example, a rate is not presented as a count; N/A is not treated as zero). This is the most important criterion.
- completeness: covers the overall picture, positioning, errors, strengths, what to improve, and a one-line cue.
- readability: a coach can read it quickly; plain, direct language.
- analytical_depth: identifies meaningful patterns and gives concrete, actionable adjustments that follow from the data.
List every unsupported claim (a number, comparison, or tendency the data does not support) in unsupported_claims.

Differences in tone, wording, or formatting are not factual errors; do not penalize them under factual_accuracy. Then state which note you would rather give the coach, or tie."""


def judge(case: dict, text_a: str, text_b: str, client: Any, seed: int) -> dict:
    """Blind comparison with randomized order. Returns scores keyed 'a'/'b'."""
    flip = random.Random(seed).random() < 0.5
    first, second = (text_b, text_a) if flip else (text_a, text_b)
    data = build_report_input(**case["inputs"])
    started = time.monotonic()
    resp = client.responses.create(
        model=JUDGE_MODEL, instructions=JUDGE_INSTRUCTIONS, store=False, reasoning={"effort": "medium"},
        input=f"RECORDING DATA\n{data}\n\nREPORT 1\n{first}\n\nREPORT 2\n{second}",
        text={"format": {"type": "json_schema", "name": "grades", "schema": JUDGE_SCHEMA, "strict": True}},
        max_output_tokens=4000)
    grades = json.loads(resp.output_text)
    a, b = (grades["report_2"], grades["report_1"]) if flip else (grades["report_1"], grades["report_2"])
    preferred = {"tie": "tie", "report_1": "b" if flip else "a", "report_2": "a" if flip else "b"}[grades["preferred"]]
    usage = resp.usage
    return {"a": a, "b": b, "preferred": preferred, "latency_s": time.monotonic() - started,
            "cost_usd": cost_usd(JUDGE_MODEL, usage.input_tokens,
                                 getattr(usage.input_tokens_details, "cached_tokens", 0) or 0, usage.output_tokens)}


def run_all(cases: list[dict], variant_names: list[str], repeats: int = 1,
            judge_against: list[str] | None = None, workers: int = 8) -> dict:
    """Generate every (case, variant, repeat), then judge production cases:
    the stored GPT-4o-mini report vs each variant in judge_against."""
    import openai
    client = openai.OpenAI(timeout=60, max_retries=2)
    jobs = [(c, VARIANTS[v], r) for c in cases for v in variant_names for r in range(repeats)]

    def _gen(job):
        case, variant, rep = job
        return {**generate(case, variant, client), "repeat": rep}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        generations = list(pool.map(_gen, jobs))

    judgments = []
    if judge_against:
        by_key = {(g["case"], g["variant"], g["repeat"]): g for g in generations}
        pairs = [(c, v) for c in cases if c.get("historical_report") for v in judge_against]

        def _judge(pair):
            case, variant = pair
            new = by_key.get((case["id"], variant, 0))
            if not new or not new.get("text"):
                return {"case": case["id"], "variant": variant, "error": "no report to judge"}
            seed = int(hashlib.sha256(f"{case['id']}:{variant}".encode()).hexdigest(), 16) & 0xFFFF
            try:
                return {"case": case["id"], "variant": variant,
                        **judge(case, case["historical_report"], new["text"], client, seed)}
            except Exception as exc:
                return {"case": case["id"], "variant": variant, "error": f"{type(exc).__name__}: {exc}"}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            judgments = list(pool.map(_judge, pairs))
    return {"generations": generations, "judgments": judgments}
