# Scouting-report model migration and evaluation — 2026-12-23

## Decision

The AI scouting report moves from `gpt-4o-mini` (shut down by OpenAI on
**2027-01-14**) to **`gpt-6.1-terra` at reasoning effort `low`**, called through
the Responses API with strict Structured Outputs. Measured on the same recording
data, the new reports are far more accurate than the GPT-4o-mini reports coaches
have been reading, follow the prompt's rules, and keep the stored format the
recording page already parses. `gpt-6-luna` (OpenAI's listed replacement) at
effort `none` was the runner-up: equally reliable, 12x cheaper, about half the
latency, but less accurate in blind grading. Switching is one environment
variable (`SCOUTING_REPORT_MODEL=gpt-6-luna`, `SCOUTING_REPORT_REASONING_EFFORT=none`).

**Update 2026-12-24.** A follow-up validation
([2026-12-24-scouting-validation.md](2026-12-24-scouting-validation.md)) added an
automatic fallback (when the primary gives no report, `gpt-6-luna` at effort
`none` is asked once), stopped the report input from passing contradictory
computer-vision counts and an undefined "0%" rally win rate as facts, and
replaced the same-family judge with an independent claim-by-claim review. It
also found that the deployed worker still runs the pre-migration `gpt-4o-mini`
code until the next `modal deploy`.

## What changed in the integration

| Before | After |
|---|---|
| Model id hard-coded in `backend/pipeline/run.py` | `ScoutingModelConfig` in `backend/pipeline/config.py`, overridable by env (`SCOUTING_REPORT_MODEL`, `SCOUTING_REPORT_REASONING_EFFORT`); no other code names a model |
| Chat Completions, `max_tokens=500`, `temperature=0.3` | Responses API, `max_output_tokens=2000` (room for reasoning tokens), no sampling parameters (GPT-6 models reject `temperature` unless effort is `none`), `store=false` |
| Free text split into sections by a frontend regex | Strict JSON schema with the six sections, validated, cleaned (markdown, dashes), and rendered to the same `1) Match Snapshot …` text stored since launch |
| Every exception swallowed, no timeout policy | 40 s request timeout; SDK retries (2, with backoff, honoring `Retry-After`) for timeouts, connection errors, 429 and 5xx; one re-ask for incomplete or invalid output; configuration errors (retired model, bad parameter) reported with the model id; generation never fails a run |
| Prompt builder crashed on `None` counts or NaN fps (losing the report) | Inputs sanitized; missing data rendered as `N/A`, not as misleading zeros (e.g. "0% win rate" on zero net approaches) |
| — | Every run logs model, attempts, latency, tokens (incl. cached and reasoning), and any number the report cites that is not in the data |

Code: `backend/pipeline/scouting.py`; tests: `backend/tests/test_scouting_report.py`
(25 cases incl. API errors, rate limits, timeouts, malformed/incomplete output,
invalid, missing, and very large inputs); frontend compatibility:
`frontend/web/lib/scoutingReport.test.mjs`.

## Method

* **Data.** 27 production recordings that have a stored GPT-4o-mini report,
  exported read-only with ids and names removed (kept out of git), plus 6
  synthetic edge cases checked in (`backend/eval/scouting/cases.py`): a 40-second
  clip, a recording processed before summaries existed, no statistics at all,
  corrupt values (NaN fps, negative/string counts, malformed shots), a 90-minute
  session with 1,500 player shots, and a left-handed player with backhand errors.
  All 27 production recordings are short pilot clips (2–63 s, 1–4 rallies), so
  they test whether a model refuses to over-read tiny samples; the synthetic
  full-length cases test depth.
* **Variants**, each run twice per case (330 generations): the old call exactly
  as it was (`legacy-gpt-4o-mini`), the new prompt and format on the old model
  (`gpt-4o-mini-structured`, a control), `gpt-6-luna` at effort `none` and `low`,
  and `gpt-6.1-terra` at `low`. The 27 stored production reports were scored too.
* **Deterministic checks** against the prompt's own rules, plus parsing every
  report with the recording page's actual parser (Node).
* **Blind pairwise judge**: `gpt-6.2-sol` compared each stored GPT-4o-mini report
  with a new report for the same recording, order randomized, scoring factual
  accuracy, completeness, readability, and analytical depth (1–5) and listing
  unsupported claims, with instructions not to treat style as a factual error.

## Results

### Rule compliance and reliability (production cases; 54 reports per variant)

| | Stored GPT-4o-mini | GPT-4o-mini, same call today | Control: GPT-4o-mini + new format | GPT-6 Luna `none` | GPT-6 Luna `low` | **GPT-6.1 Terra `low`** |
|---|---|---|---|---|---|---|
| Report produced | 27/27 | 100% | 100% | 100% | 100% | **100%** |
| Parses into all six sections on the recording page | 100% | 100% | 100% | 100% | 100% | **100%** |
| Same structure across both runs (all 33 cases) | — | 97% | 100% | 100% | 100% | **100%** |
| Cites a number not in the data | 0% | 2% | 11% | 0% | 0% | **0%** |
| Uses words the prompt bans ("solid", "focus on", …) | 63% | 31% | 24% | 0% | 0% | **0%** |
| Says the sample is small (all 27 recordings are) | 41% | 41% | 19% | 100% | 100% | **100%** |
| Calls a clip a "match" | 33% | 0% | 0% | 0% | 0% | **0%** |
| Coaching cue is one sentence under 15 words | 78% | 100% | 100% | 100% | 98% | **100%** |
| Small-sample acknowledgment, synthetic cases | — | 4/6 | 4/6 | 5/6 | 4/6 | **6/6** |
| Corrupt-input case | — | crashed (no report) | handled | handled | handled | **handled** |

### Blind judge (stored GPT-4o-mini report → new report, same recording; 27 pairs each)

| New variant | Factual accuracy | Completeness | Readability | Analytical depth | Unsupported claims per report | Judge preferred |
|---|---|---|---|---|---|---|
| Control: GPT-4o-mini + new format | 3.00 → 2.67 | 4.26 → 3.59 | 4.48 → 4.70 | 2.59 → 2.37 | 4.00 → 3.19 | old 16, new 11 |
| GPT-6 Luna `none` | 2.44 → 4.48 | 4.26 → 4.15 | 4.52 → 4.93 | 2.22 → 3.85 | 4.41 → 0.59 | new 26, old 1 |
| GPT-6 Luna `low` | 2.44 → 4.56 | 4.11 → 4.11 | 4.41 → 4.96 | 2.30 → 3.78 | 4.63 → 0.56 | new 26, old 1 |
| **GPT-6.1 Terra `low`** | 2.44 → **4.78** | 4.26 → 3.85 | 4.52 → 4.93 | 2.30 → 3.85 | 5.07 → **0.26** | **new 27, old 0** |

Head to head on factual accuracy, Terra scored higher than Luna `none` on 11
recordings, lower on 4, and the same on 12. The judge's unsupported-claim lists
show what changed: the stored reports contained 119 across 27 recordings (for
example, presenting the clip's duration as a rally's duration, reading "46%
backhand error rate" as "46% of your errors were backhands", or drawing net-game
conclusions from two rallies). Luna's 16 were mostly treating a rally-end label
as certain where the pipeline's own error tally disagrees; Terra's 7 were mostly
wording ("more than 10 feet" for a "10+ feet" band).

### Quality differences

* **Accuracy and honesty.** The decisive gain. The old model drew conclusions
  from one or two rallies in most production reports and routinely
  misinterpreted rates; the new models state the sample is small and keep claims
  to what the data shows.
* **Completeness.** Slightly lower for Terra (3.85 vs 4.26): on 2-second to
  1-minute clips it says a section cannot be judged rather than filling it. That
  is the behavior the prompt asks for, not missing coverage; on the full-length
  synthetic cases every section was substantive.
* **Depth and readability.** Both GPT-6 models give concrete drills tied to the
  numbers (e.g. crosscourt backhands to a deep target when the backhand error
  rate is 46%); the old reports leaned on generic advice ("adjust your
  positioning to be more aggressive"). Stylistic differences were not counted as
  regressions.
* **The control isolates the cause.** The new prompt and Structured Outputs on
  GPT-4o-mini did not improve accuracy (and lowered small-sample honesty), so the
  gains come from the model, while the format change buys reliability: valid
  structure on every run and no regex dependence.

Example, synthetic 20-minute recording of a left-handed player (first run of each):

> **GPT-4o-mini (old call):** "Most errors came from your backhand at 46%. … You need to adjust your positioning to be more aggressive. … Get closer to the baseline to take control of the rallies."
>
> **GPT-6.1 Terra:** "Your backhand error rate was 46%, and 11 of your errors went long. Give the backhand more clearance and finish with the ball dropping inside the baseline. … Recover forward and give your backhand room to drop."

### Latency and cost (per report, production cases)

| | Mean / p95 latency | Tokens in / out (reasoning) | Cost per report | Per 1,000 reports |
|---|---|---|---|---|
| GPT-4o-mini (old) | 3.1 s / 3.9 s | 607 / 197 (0) | $0.00021 | $0.21 |
| GPT-6 Luna `none` | 2.0 s / 2.5 s | 712 / 185 (0) | $0.00016 | $0.16 |
| GPT-6 Luna `low` | 3.5 s / 5.1 s | 712 / 442 (260) | $0.00029 | $0.29 |
| **GPT-6.1 Terra `low`** | 4.0 s / 5.0 s | 712 / 248 (90) | **$0.00195** | **$1.95** |

Prices: developers.openai.com model pages, 2026-12-23 (Terra $1 / $5 per million
input/output tokens; Luna $0.10 / $0.50; GPT-4o-mini $0.15 / $0.60). The report
is generated once per processed recording inside a run that takes minutes, so
the extra two seconds and roughly two dollars per thousand recordings do not
affect users or budget at CourtCheck's volume (43 recordings to date). The whole
evaluation cost $0.90 (363 generations, 108 judgments).

## Caveats

* The judge is an OpenAI GPT-6 model grading GPT-6 outputs; the deterministic
  checks, which agree with it, carry no such bias. Absolute judge scores vary
  between runs (the same stored reports scored 2.44 and 3.00 for factual accuracy
  in two runs); compare scores within a run.
* Production recordings are all short pilot clips; full-length behavior rests on
  6 synthetic cases. Re-run the comparison once real match-length recordings exist.
* Handedness for production cases comes from the player's current profile, which
  may have been edited after the stored report was written.
* The old model's variants stop working on 2027-01-14; after that, the stored
  reports remain the historical baseline.

## Reproduce

See `backend/eval/scouting/README.md`. Results and the production export stay in
`backend/eval/scouting/.cache/` (gitignored).
