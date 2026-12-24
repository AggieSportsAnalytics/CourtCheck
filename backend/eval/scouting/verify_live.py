"""Live check of the production scouting-report path through the production
OpenAI account (Modal secret "openai-secrets"). Ephemeral: `modal run` starts a
CPU container (Python 3.10, like the worker) and deploys nothing.

    python -m backend.eval.scouting.cases --export                 # once; read-only, gitignored
    modal run backend/eval/scouting/verify_live.py --mode live     # model access, fallback, timeouts
    modal run backend/eval/scouting/verify_live.py --mode quality  # reports for manual review

`live` reports the effective ScoutingModelConfig under the production secret,
retrieves the primary, fallback and legacy models, calls the primary and the
fallback model with the production request builder on --cases, runs the
pipeline entry point exactly as run.py calls it, forces the fallback (unknown
model id, rejected parameter, unresponsive primary) and lets every request time
out. `quality` generates reports for --cases (primary) and --luna (fallback
model) for review. Everything is written to .cache/ (gitignored): reports are
derived from production data.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import modal

CACHE = Path(__file__).resolve().parent / ".cache"
LIVE_CASES = "synthetic-lefty-backhand-errors,production-14,synthetic-missing-everything"
QUALITY_CASES = ("production-02,production-03,production-04,production-05,production-06,production-07,"
                 "production-10,production-14,production-15,production-21,production-25,"
                 "synthetic-short-recording,synthetic-missing-summaries,synthetic-missing-everything,"
                 "synthetic-invalid-values,synthetic-large-recording,synthetic-lefty-backhand-errors")
LUNA_CASES = "production-04,production-07,production-14,synthetic-missing-everything,synthetic-lefty-backhand-errors"
UNRESPONSIVE_TIMEOUT_SEC = 0.25
SECTION_KEYS = ("matchSnapshot", "positioningTendencies", "errorPatterns", "strengths", "areasToImprove",
                "oneLineAdjustment")

app = modal.App("courtcheck-scouting-verify")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("openai>=2,<3", "httpx")  # same pin as requirements.txt
    .add_local_python_source("backend")
)


def _redact(text: str) -> str:
    return re.sub(r"sk-[A-Za-z0-9_\-*]{6,}", "sk-<redacted>", text)


class RecordingClient:
    """Wraps the real client and records each responses.create call: request
    parameters (prompt text omitted), served model id, status, usage, latency.
    `timeouts` imposes a per-model request timeout to simulate an unresponsive
    model; the SDK still applies its own retries."""

    def __init__(self, client: Any, timeouts: dict | None = None):
        self._client = client
        self._timeouts = timeouts or {}
        self.calls: list[dict] = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **params):
        fmt = params["text"]["format"]
        record = {"request": {k: v for k, v in params.items() if k not in ("instructions", "input", "text")},
                  "format": {"type": fmt["type"], "strict": fmt["strict"]}}
        extra = {"timeout": self._timeouts[params["model"]]} if params["model"] in self._timeouts else {}
        started = time.monotonic()
        try:
            response = self._client.responses.create(**params, **extra)
        except Exception as exc:
            record.update(error=_redact(f"{type(exc).__name__}: {exc}")[:400],
                          latency_s=round(time.monotonic() - started, 2))
            self.calls.append(record)
            raise
        record.update(latency_s=round(time.monotonic() - started, 2), served_model=response.model,
                      status=response.status, service_tier=getattr(response, "service_tier", None),
                      usage=response.usage.model_dump() if response.usage else None,
                      output_types=[getattr(item, "type", None) for item in response.output or []])
        self.calls.append(record)
        return response


def _result(result: Any) -> dict:
    out = asdict(result)
    out.pop("sections", None)
    if out.get("error"):
        out["error"] = _redact(out["error"])[:400]
    return out


def _captured(fn, *args, **kwargs) -> tuple[Any, list[str], float]:
    buffer = io.StringIO()
    started = time.monotonic()
    with contextlib.redirect_stdout(buffer):
        value = fn(*args, **kwargs)
    return value, _redact(buffer.getvalue()).splitlines(), round(time.monotonic() - started, 2)


def _openai_client(config: Any) -> Any:
    import openai
    return openai.OpenAI(timeout=config.request_timeout_sec, max_retries=config.sdk_max_retries)


@app.function(image=image, secrets=[modal.Secret.from_name("openai-secrets")], timeout=1200)
def live(cases: list[dict]) -> dict:
    import os

    import openai

    from backend.eval.scouting.legacy import LEGACY_MODEL
    from backend.pipeline.config import ScoutingModelConfig
    from backend.pipeline.scouting import build_report_input, generate_scouting_report, request_scouting_report

    config = ScoutingModelConfig()
    fallback = config.fallback()
    out: dict = {
        "python": sys.version.split()[0], "openai_sdk": openai.__version__,
        "env": {"OPENAI_API_KEY set": bool(os.environ.get("OPENAI_API_KEY")),
                "variable names": sorted(k for k in os.environ if k.startswith(("OPENAI", "SCOUTING"))),
                **{k: os.environ.get(k) for k in ("SCOUTING_REPORT_MODEL", "SCOUTING_REPORT_REASONING_EFFORT",
                                                  "SCOUTING_REPORT_FALLBACK_MODEL",
                                                  "SCOUTING_REPORT_FALLBACK_REASONING_EFFORT")}},
        "effective_config": asdict(config),
    }
    client = _openai_client(config)

    out["models"] = {}
    for model in dict.fromkeys([config.model, fallback.model if fallback else None, LEGACY_MODEL]):
        if not model:
            continue
        try:
            out["models"][model] = client.models.retrieve(model).model_dump()
        except Exception as exc:
            out["models"][model] = {"error": _redact(f"{type(exc).__name__}: {exc}")[:300]}

    out["direct"] = []
    for case in cases:
        data = build_report_input(**case["inputs"])
        for cfg in (config, fallback):
            if cfg is None:
                continue
            rec = RecordingClient(client)
            result = request_scouting_report(data, cfg, rec)
            out["direct"].append({"case": case["id"], "data": data, "sections": result.sections,
                                  "result": _result(result), "calls": rec.calls})

    first = cases[0]["inputs"]
    short = replace(config, request_timeout_sec=UNRESPONSIVE_TIMEOUT_SEC, sdk_max_retries=0)
    scenarios = {
        # Exactly how run.py calls it: config from the environment, SDK client built inside.
        "pipeline_entry_point": ({}, None),
        "unknown_primary_model": ({"config": replace(config, model=f"{config.model}-does-not-exist")},
                                  RecordingClient(client)),
        "rejected_parameter": ({"config": replace(config, reasoning_effort="not-an-effort")}, RecordingClient(client)),
        # The primary never answers in time: the SDK retries it, then the fallback answers.
        "unresponsive_primary": ({"config": config},
                                 RecordingClient(client, timeouts={config.model: UNRESPONSIVE_TIMEOUT_SEC})),
        "everything_times_out": ({"config": short}, RecordingClient(_openai_client(short))),
    }
    out["scenarios"] = {}
    for name, (kwargs, rec) in scenarios.items():
        if rec is not None:
            kwargs = dict(kwargs, client=rec)
        try:
            text, logs, elapsed = _captured(generate_scouting_report, **first, **kwargs)
            raised = None
        except Exception as exc:  # must not happen: the entry point never raises
            text, logs, elapsed, raised = None, [], 0.0, f"{type(exc).__name__}: {exc}"
        out["scenarios"][name] = {"text": text, "logs": logs, "elapsed_s": elapsed, "raised": raised,
                                  "calls": rec.calls if rec else None}
    return out


@app.function(image=image, secrets=[modal.Secret.from_name("openai-secrets")], timeout=1800)
def quality(cases: list[dict], luna_ids: list[str]) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    from backend.pipeline.config import ScoutingModelConfig
    from backend.pipeline.scouting import build_report_input, request_scouting_report

    config = ScoutingModelConfig()
    client = _openai_client(config)
    jobs = [(c, config) for c in cases]
    if config.fallback() is not None:
        jobs += [(c, config.fallback()) for c in cases if c["id"] in luna_ids]

    def _run(job):
        case, cfg = job
        data = build_report_input(**case["inputs"])
        rec = RecordingClient(client)
        result = request_scouting_report(data, cfg, rec)
        return {"case": case["id"], "data": data, "sections": result.sections, "result": _result(result),
                "calls": rec.calls}

    with ThreadPoolExecutor(max_workers=6) as pool:
        return {"effective_config": asdict(config), "generations": list(pool.map(_run, jobs))}


# --- local post-processing ------------------------------------------------------


def frontend_parse(texts: list) -> list:
    # Resolved here: in the container this file is mounted at /root, outside the repository.
    parser = Path(__file__).resolve().parents[3] / "frontend" / "web" / "scripts" / "parse-scouting-reports.mjs"
    proc = subprocess.run(["node", str(parser)], input=json.dumps(texts), capture_output=True, text=True,
                          check=True, cwd=parser.parent)
    return json.loads(proc.stdout)


def cost_usd(model: str, usage: dict | None) -> float | None:
    from backend.eval.scouting.harness import PRICES
    if not usage or model not in PRICES:
        return None
    price_in, price_cached, price_out = PRICES[model]
    details = usage.get("input_tokens_details") or {}
    cached = details.get("cached_tokens") or 0
    written = details.get("cache_write_tokens") or 0  # billed at 1.25x input for GPT-6 (30-minute cache)
    uncached = usage["input_tokens"] - cached - written
    return (uncached * price_in + cached * price_cached + written * price_in * 1.25
            + usage["output_tokens"] * price_out) / 1e6


def _annotate_calls(calls: list[dict]) -> None:
    for call in calls or []:
        call["cost_usd"] = cost_usd(call["request"]["model"], call.get("usage"))


def _frontend_check(rows: list[dict]) -> None:
    """Every report through the recording page's parser: all six sections must
    come back exactly as the backend wrote them."""
    from backend.pipeline.scouting import SECTIONS
    texts = [r["result"]["text"] if "result" in r else r["text"] for r in rows]
    for row, parsed, text in zip(rows, frontend_parse(texts), texts):
        if not text:
            row["frontend"] = None
            continue
        sections = row.get("sections")
        six = bool(parsed) and all((parsed.get(k) or "").strip() for k in SECTION_KEYS)
        exact = None
        if sections:
            exact = parsed == {k: sections[key] for k, (key, _) in zip(SECTION_KEYS, SECTIONS)}
        row["frontend"] = {"six_sections": six, "matches_backend_sections": exact}


def _print_live(results: dict) -> None:
    print("\n== environment (values of SCOUTING_* only; no secrets)")
    print(json.dumps(results["env"], indent=1))
    print("effective config:", json.dumps(results["effective_config"]))
    print(f"python {results['python']}, openai SDK {results['openai_sdk']}")
    print("\n== models.retrieve")
    for model, info in results["models"].items():
        print(f"  {model}: {json.dumps(info)}")
    print("\n== direct calls (production request builder and schema)")
    for row in results["direct"]:
        r = row["result"]
        for call in row["calls"]:
            usage = call.get("usage") or {}
            print(f"  {row['case']:<32} requested={call['request']['model']:<14} served={call.get('served_model')} "
                  f"status={call.get('status')} latency={call['latency_s']}s in={usage.get('input_tokens')} "
                  f"out={usage.get('output_tokens')} reasoning={(usage.get('output_tokens_details') or {}).get('reasoning_tokens')} "
                  f"cost=${(call.get('cost_usd') or 0):.5f} error={call.get('error')}")
        print(f"    -> report={'yes' if r['text'] else 'no'} attempts={r['attempts']} "
              f"frontend={row.get('frontend')} error={r['error']}")
        print(f"    request params: {json.dumps(row['calls'][0]['request'])} format={row['calls'][0]['format']}")
    print("\n== scenarios (generate_scouting_report)")
    for name, s in results["scenarios"].items():
        print(f"  -- {name}: report={'yes' if s['text'] else 'no'} raised={s['raised']} elapsed={s['elapsed_s']}s "
              f"frontend={s.get('frontend')}")
        for line in s["logs"]:
            print(f"     {line[:300]}")
        for call in s["calls"] or []:
            print(f"     call requested={call['request']['model']} effort={call['request'].get('reasoning')} "
                  f"served={call.get('served_model')} latency={call['latency_s']}s error={call.get('error')}")


def _print_quality(results: dict) -> None:
    from backend.eval.scouting.cases import load_cases
    from backend.eval.scouting.harness import check
    cases = {c["id"]: c for c in load_cases()}
    print(f"\n{'case':<34}{'model':<15}{'ok':<4}{'s':>6}{'in':>6}{'out':>6}{'rsn':>5}{'cost':>9}  six exact "
          "words unsupported% numbers banned")
    for g in results["generations"]:
        r, call = g["result"], (g["calls"] or [{}])[-1]
        usage = call.get("usage") or {}
        g["checks"] = check(r["text"], g["data"], cases[g["case"]])
        c, fe = g["checks"], g.get("frontend") or {}
        print(f"{g['case']:<34}{r['model']:<15}{'y' if r['text'] else 'n':<4}{r['latency_s']:>6.1f}"
              f"{r['input_tokens']:>6}{r['output_tokens']:>6}{r['reasoning_tokens']:>5}"
              f"{sum(x.get('cost_usd') or 0 for x in g['calls']):>9.5f}  {fe.get('six_sections')!s:<4}"
              f"{fe.get('matches_backend_sections')!s:<6}{c.get('words', '-')!s:>4} "
              f"{c.get('unsupported_percentages', '-')!s:<12}{c.get('unsupported_numbers', '-')!s:<10}"
              f"{c.get('banned_phrases', '-')}")


@app.local_entrypoint()
def main(mode: str = "live", cases: str = "", luna: str = LUNA_CASES, out: str = ""):
    from backend.eval.scouting.cases import load_cases
    by_id = {c["id"]: c for c in load_cases()}
    names = (cases or (LIVE_CASES if mode == "live" else QUALITY_CASES)).split(",")
    missing = [n for n in names if n not in by_id]
    if missing:
        sys.exit(f"Unknown cases {missing}; run `python -m backend.eval.scouting.cases --export` first.")
    selected = [{"id": n, "inputs": by_id[n]["inputs"]} for n in names]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = Path(out) if out else CACHE / f"verify-{mode}-{stamp}.json"
    if mode == "live":
        results = live.remote(selected)
        for row in results["direct"]:
            _annotate_calls(row["calls"])
        _frontend_check(results["direct"])
        scenario_rows = list(results["scenarios"].values())
        for s in scenario_rows:
            _annotate_calls(s["calls"])
        _frontend_check(scenario_rows)
        _print_live(results)
    elif mode == "quality":
        results = quality.remote(selected, luna.split(",") if luna else [])
        for g in results["generations"]:
            _annotate_calls(g["calls"])
        _frontend_check(results["generations"])
        _print_quality(results)
    else:
        sys.exit("--mode must be live or quality")
    calls = ([c for r in results.get("direct", []) for c in r["calls"]]
             + [c for s in results.get("scenarios", {}).values() for c in s["calls"] or []]
             + [c for g in results.get("generations", []) for c in g["calls"]])
    print(f"\nAPI calls recorded: {len(calls)}; recorded cost ${sum(c.get('cost_usd') or 0 for c in calls):.4f} "
          "(the pipeline_entry_point scenario builds its own client and is not recorded; see its log line)")
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=1))
    print(f"Wrote {path}")
