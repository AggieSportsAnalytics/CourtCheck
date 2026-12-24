"""Summarize .cache/results.json from backend/eval/scouting/modal_app.py.

Scores every generated report and every stored GPT-4o-mini report with the
deterministic checks, parses each with the recording page's own parser (Node),
and aggregates quality, latency, tokens, cost, structural consistency across
repeats, and the blind judge's grades. Prints a markdown summary and writes it
to .cache/summary.md (aggregates only; no report text).

    python -m backend.eval.scouting.summarize
"""

from __future__ import annotations

import json
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

from backend.eval.scouting.cases import load_cases
from backend.eval.scouting.harness import check
from backend.eval.scouting.legacy import legacy_prompt

ROOT = Path(__file__).resolve().parents[3]
CACHE = Path(__file__).resolve().parent / ".cache"
PARSER = ROOT / "frontend" / "web" / "scripts" / "parse-scouting-reports.mjs"
SECTION_KEYS = ("matchSnapshot", "positioningTendencies", "errorPatterns", "strengths", "areasToImprove",
                "oneLineAdjustment")


def frontend_parse(texts: list) -> list:
    out = subprocess.run(["node", str(PARSER)], input=json.dumps(texts), capture_output=True, text=True,
                         check=True, cwd=PARSER.parent)
    return json.loads(out.stdout)


def _pct(n: int, d: int) -> str:
    return f"{100 * n / d:.0f}% ({n}/{d})" if d else "n/a"


def _mean(values: list) -> float:
    return statistics.fmean(values) if values else float("nan")


def _p95(values: list) -> float:
    return sorted(values)[max(0, int(round(0.95 * len(values))) - 1)] if values else float("nan")


def main() -> None:
    results = json.loads((CACHE / "results.json").read_text())
    cases = {c["id"]: c for c in load_cases()}
    rows = []
    for g in results["generations"]:
        rows.append({**g, "source": cases[g["case"]]["source"], **check(g.get("text"), g.get("data"), cases[g["case"]])})
    for c in cases.values():  # the stored reports, scored against the prompt that produced them
        if c.get("historical_report"):
            data = legacy_prompt(**c["inputs"])
            rows.append({"case": c["id"], "variant": "stored-gpt-4o-mini", "source": "production", "repeat": 0,
                         "text": c["historical_report"], **check(c["historical_report"], data, c)})

    parsed = frontend_parse([r.get("text") for r in rows])
    for r, sections in zip(rows, parsed):
        r["six_sections"] = bool(sections) and all((sections.get(k) or "").strip() for k in SECTION_KEYS)
        cue = (sections or {}).get("oneLineAdjustment") or ""
        r["cue_ok"] = bool(cue) and len(cue.split()) < 15 and cue.count(". ") == 0

    lines = ["| Variant | Source | Reports | Six sections parse | Unsupported numbers (reports) | Banned phrases | "
             "Over 220 words | Small sample flagged | Says 'match' | Cue < 15 words | Latency mean / p95 (s) | "
             "Tokens in / out / reasoning | Cost per report |",
             "|" + "---|" * 13]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["variant"], r["source"])].append(r)
    order = ["stored-gpt-4o-mini", *results["variants"]]
    for variant in order:
        for source in ("production", "synthetic"):
            rs = groups.get((variant, source))
            if not rs:
                continue
            ok = [r for r in rs if r.get("generated")]
            req = [r for r in ok if r["small_sample_required"]]
            lat = [r["latency_s"] for r in rs if r.get("latency_s")]
            tok = [r for r in ok if r.get("input_tokens") is not None]
            cost = [r["cost_usd"] for r in ok if r.get("cost_usd") is not None]
            lines.append(
                f"| {variant} | {source} | {_pct(len(ok), len(rs))} | {_pct(sum(r['six_sections'] for r in ok), len(ok))} | "
                f"{_pct(sum(bool(r['unsupported_numbers']) for r in ok), len(ok))} | "
                f"{_pct(sum(bool(r['banned_phrases']) for r in ok), len(ok))} | "
                f"{_pct(sum(r['words'] > 220 for r in ok), len(ok))} | "
                f"{_pct(sum(r['small_sample_flagged'] for r in req), len(req))} | "
                f"{_pct(sum(r['says_match'] for r in ok), len(ok))} | "
                f"{_pct(sum(r['cue_ok'] for r in ok), len(ok))} | "
                + (f"{_mean(lat):.1f} / {_p95(lat):.1f} | " if lat else "n/a | ")
                + (f"{_mean([r['input_tokens'] for r in tok]):.0f} / {_mean([r['output_tokens'] for r in tok]):.0f} / "
                   f"{_mean([r.get('reasoning_tokens', 0) for r in tok]):.0f} | " if tok else "n/a | ")
                + (f"${_mean(cost):.5f} |" if cost else "n/a |"))

    errors = defaultdict(list)
    for r in rows:
        if r.get("error"):
            errors[r["variant"]].append(f"{r['case']}: {r['error'][:160]}")

    consistency = []
    for variant in results["variants"]:
        by_case = defaultdict(list)
        for r in rows:
            if r["variant"] == variant:
                by_case[r["case"]].append(r)
        stable = [all(x.get("six_sections") for x in rs) for rs in by_case.values() if len(rs) > 1]
        consistency.append(f"| {variant} | {_pct(sum(stable), len(stable))} |")

    judge_lines = []
    judged = defaultdict(list)
    for j in results.get("judgments", []):
        judged[j["variant"]].append(j)
    for variant, js in judged.items():
        ok = [j for j in js if "error" not in j]
        if not ok:
            continue
        def avg(side, key):
            return _mean([j[side][key] for j in ok])
        claims = lambda side: _mean([len(j[side]["unsupported_claims"]) for j in ok])
        prefs = [j["preferred"] for j in ok]
        judge_lines.append(
            f"| {variant} | {len(ok)} | "
            + " | ".join(f"{avg('a', k):.2f} → {avg('b', k):.2f}"
                         for k in ("factual_accuracy", "completeness", "readability", "analytical_depth"))
            + f" | {claims('a'):.2f} → {claims('b'):.2f} | new {prefs.count('b')}, old {prefs.count('a')}, tie {prefs.count('tie')} | "
            f"${sum(j['cost_usd'] for j in ok):.3f} |")

    out = ["## Deterministic checks", *lines, "", "## Structure consistent across repeats", "| Variant | Cases |",
           "|---|---|", *consistency, "",
           "## Blind pairwise judge (stored GPT-4o-mini report → new variant; 1-5)",
           "| Variant | Pairs | Factual accuracy | Completeness | Readability | Analytical depth | Unsupported claims / report | Preferred | Judge cost |",
           "|---|---|---|---|---|---|---|---|---|", *judge_lines, "", "## Errors"]
    for variant, errs in errors.items():
        out += [f"- {variant}: {len(errs)}"] + [f"  - {e}" for e in errs[:6]]
    text = "\n".join(out)
    (CACHE / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
