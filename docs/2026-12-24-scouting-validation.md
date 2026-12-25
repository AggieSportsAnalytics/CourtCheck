# Scouting-report validation — 2026-12-24

Independent check of the 2026-12-23 move from `gpt-4o-mini` (OpenAI shuts it
down on **2027-01-14**) to `gpt-6.1-terra`
([evaluation](2026-12-23-scouting-model-evaluation.md)), plus an automatic
fallback to `gpt-6-luna`.

## Verdict

* **The repository is migrated; production is not.** The deployed Modal app
  `tennis-modal` is v135, deployed 2026-09-14 from commit `79b3203` (plus
  uncommitted changes), which still calls `gpt-4o-mini` through Chat
  Completions. The migration (`9ad5c23c`, 2026-12-23) and everything below
  reach coaches only after `modal deploy backend/app.py`. Without that deploy,
  new recordings stop getting a scouting report on 2027-01-14 (the old code
  catches the error and stores no report; processing itself still succeeds).
* **The new call works against the production OpenAI account.** Through the
  `openai-secrets` Modal secret, `gpt-6.1-terra` and `gpt-6-luna` both answer
  with valid strict JSON that renders and parses on the recording page; the
  API reports `shutdown_date: null` for both and `2027-01-14` for
  `gpt-4o-mini`. The secret sets no `SCOUTING_REPORT_*` override, so the code
  defaults apply.
* **Fallback added and proven live** (`87fbf50c`): an unknown model id (404), a
  rejected parameter (400) and an unresponsive primary (timeouts after the SDK
  retries) each produced a `gpt-6-luna` report; when every request timed out,
  generation returned no report and raised nothing.
* **The review found the report input papering over bad computer-vision
  numbers**, and the models repeating them as facts ("one 132-shot rally" in a
  46-second clip). Fixed in `5d4157c6`; the final reports name the
  contradiction in every affected case (11 of 11 Terra, 3 of 3 Luna) and state
  none of the flagged counts as facts.
* **Keep `gpt-6.1-terra` as primary.** On the same cases it outscored
  `gpt-6-luna` in this independent review (14.2 vs 13.6 of 16 after the fix,
  13.0 vs 11.6 before), at about 13 times the cost ($2.20 vs $0.17 per 1,000
  reports).

## Method

* **Code review** of `backend/pipeline/scouting.py`, `ScoutingModelConfig`,
  the caller in `run.py`, the eval tooling, and the recording-page parser
  (`frontend/web/lib/scoutingReport.ts`).
* **Live calls** from an ephemeral Modal app (`backend/eval/scouting/verify_live.py`,
  app `courtcheck-scouting-verify`; nothing deployed) with the production
  secret, on Python 3.10.17 (the worker's version) and openai SDK 2.54.0 (what
  `openai>=2,<3` resolves to today; 2.43.0 locally). A recording wrapper around
  the real client logged each request's parameters (prompt text omitted), the
  model id the API served, status, latency and usage. The live check ran twice
  with the same result.
* **Data.** A read-only, anonymized export of the 27 `done` production
  recordings that have stored reports (recording ids replaced by 8-character
  SHA-256 prefixes, no names, dates or paths; kept in the gitignored
  `backend/eval/scouting/.cache/`). Eleven were picked to cover each data
  pattern: strokes over twice the tracked shots (03, 04, 05, 06, 07, 10, 14,
  15, 21, 25), disagreeing rally counters (02–07, 10, 14, 15), the most tracked
  shots (14, 25), a decided rally (05, 07, 21), a 2-second clip (02) and the
  only left-handed player (15). Plus the 6 synthetic cases in
  `backend/eval/scouting/cases.py`. All production clips are 2–63 s.
* **Generations.** `gpt-6.1-terra` on all 17 cases and `gpt-6-luna` on 5, three
  times: on the migrated code (baseline), after a first input/prompt fix, and on
  the final code. Production config each time (`low` and `none` effort, 2,000
  output tokens, `store=false`).
* **Independent review.** I (Claude, an Anthropic model, so outside the
  generator's model family) read every report next to the exact data block the
  model received and the raw values the builder had hidden, claim by claim,
  and scored the rubric below. Deterministic checks ran on every report:
  numbers not in the data, percentages the data gives only as counts (new
  check), banned words, length, the "match" wording, and the recording page's
  own parser (`frontend/web/scripts/parse-scouting-reports.mjs`), comparing the
  six parsed sections with the six the backend rendered.

### Rubric (0–2 each, 16 maximum)

| Criterion | 2 | 1 | 0 |
|---|---|---|---|
| Factual accuracy | every number and claim matches the data | one ambiguous or slightly wrong statement | a wrong number or false claim |
| Interpretation | rates, counts, frame-percentage bands and N/A read correctly | one misreading (strokes called shots, conflicting logs added together) | several, or a material misreading |
| Player-performance analysis | says what the data shows about this player, within the sample | thin ("sample too small" in most fields) | none |
| Trends | no trend beyond what the sample supports; evident patterns noted | one overreach or one missed pattern | invented trends |
| Depth / actionability | concrete drill tied to the observation | generic but consistent with the data | advice with nothing behind it, or against it |
| Readability | plain courtside voice | filler, jargon ("P1"), or one confusing sentence | hard to follow |
| Missing data | N/A data called not measured, nothing estimated | missing data called a "small sample" | missing data invented or read as zero |
| Contradictory CV numbers | no contradicted count stated as fact; conflicts named | a contradicted rally total stated as fact, or two conflicting logs stated side by side without saying they conflict | a contradicted stroke count or rally length stated as fact |

Unsupported claims (numbers, tendencies, or advice premises the data does not
support) are counted separately.

## A. GPT-4-series remnants

| Where | What | Live? | Action |
|---|---|---|---|
| Deployed `tennis-modal` v135 | `model="gpt-4o-mini"` in the deployed `run.py` | **Yes** | Needs `modal deploy backend/app.py` before 2027-01-14 (not done here: deploying was out of scope) |
| `backend/eval/scouting/modal_app.py` | default comparison run called `gpt-4o-mini` | Dev tool | Removed from the default run (`b7b0104c`); still selectable with `--variants` until the shutdown |
| `docs/brand-drop/mocks/upload-flow.html` | "GPT-4o report" in the comment that lists `run.py`'s phases | Describes current behaviour | Now "AI scouting report" |
| `backend/eval/scouting/legacy.py`, `harness.py` (`PRICES`, variants), `summarize.py` | the old prompt and model for comparisons; stored GPT-4o-mini reports as the baseline | No (evaluation only) | Kept |
| `frontend/web/lib/scoutingReport.ts` + test, `config.py` comment, a test error string | describe the 27 stored GPT-4o-mini reports the page still renders, or the shutdown | No | Kept |
| 2026-07-05 triage, 2026-12-23 audit and evaluation | historical | No | Kept |

Code paths, config defaults, `.env.example`, `requirements.txt` (`openai>=2,<3`
is the SDK) and the README name no GPT-4-series model. The production secret
sets no model override, so a deploy switches to `gpt-6.1-terra` with no further
change.

## B. Configuration review

| Item | Finding |
|---|---|
| Model | `gpt-6.1-terra`, effort `low`; served as `gpt-6.1-terra` (no dated snapshot), `shutdown_date: null`. The API's own error lists `none, minimal, low, medium, high, xhigh, max` as valid efforts. |
| Sampling parameters | None sent. Every recorded request was exactly `model, instructions, input, text.format, max_output_tokens=2000, store=false, reasoning.effort`. |
| Output headroom | Largest output in 84 completed responses: 475 tokens (296 reasoning) against the 2,000 cap; no response was incomplete. |
| `store=false` | Sent on every request. |
| Strict schema | `json_schema`, `strict: true`, six required string fields, `additionalProperties: false`. 84 of 84 responses parsed on the first attempt. |
| Timeout and retries | 40 s per request (Terra's slowest response was 8.9 s), 2 SDK retries for timeouts, connection errors, 408/409/429/5xx with backoff; one re-ask for invalid or incomplete output; 4xx not retried. Worst case about 2 minutes per model, about 4 with the fallback: well inside the 20-minute stale-run window, but it counts against the 30-minute Modal limit on the longest recordings. |
| Invalid / incomplete / refused output | Re-asked once, then no report (now: then the fallback). A refusal used to be logged as "not JSON"; it is now logged as `refused: <message>` (`87fbf50c`). |
| Frontend compatibility | Every report parsed into the same six sections the backend wrote. One edge case broke it: a section ending in a closing quote without sentence punctuation (`Say "step in"`) is read as a heading and the coaching cue renders empty. Fixed in the renderer (`460b44ff`); the parser is unchanged. |
| Prompt caching | The ~700-token prompt is below the 1,024-token caching minimum: 0 cached and 0 cache-write tokens in every call. The comment claiming caching applies was corrected. |
| Python 3.10 | The live check ran on 3.10.17. |

## C. Automatic fallback

`ScoutingModelConfig.fallback_model` / `fallback_reasoning_effort` (default
`gpt-6-luna` / `none`; env `SCOUTING_REPORT_FALLBACK_MODEL` /
`SCOUTING_REPORT_FALLBACK_REASONING_EFFORT`, an empty model disables it).
`request_with_fallback()` asks the primary; if it gives no report it asks the
fallback once with the same limits (never chained, skipped if identical to the
primary). The primary only gives up after the SDK retries, after the re-ask, or
on an error retrying cannot fix, so every failure falls back: retired or
inaccessible model, rejected parameter, outage or rate limit after the SDK
retries, invalid output after the re-ask, or an unexpected exception.
`generate_scouting_report()` still never raises. The log names the model that
wrote the report and the id the API served:

```
[SCOUTING] model=gpt-6.1-terra-does-not-exist effort=low ok=False served_by=None attempts=1 latency=0.1s ...
[SCOUTING] No report from gpt-6.1-terra-does-not-exist: NotFoundError from gpt-6.1-terra-does-not-exist: Error code: 404 - {'error': {'code': 'model_not_found', ...
[SCOUTING] model=gpt-6-luna effort=none ok=True served_by=gpt-6-luna attempts=1 latency=2.7s tokens in=776 (cached 0) out=270 (reasoning 0)
[SCOUTING] Report written by gpt-6-luna (fallback; gpt-6.1-terra-does-not-exist gave no report)
```

Unit tests (mocked client): primary success, config errors (404, 403, 400)
falling back, unavailability after the SDK retries (503, 429, timeout,
connection error) falling back, invalid output after the re-ask falling back,
both models failing with no report and no exception, fallback disabled or
identical to the primary, and the env overrides.

## D. Live verification (production OpenAI account)

Direct calls with the production request builder and schema (run 1 / run 2):

| Case | Model | Latency | Tokens in / out (reasoning), run 1, run 2 | Cost |
|---|---|---|---|---|
| synthetic lefty, backhand errors | gpt-6.1-terra | 3.8 / 4.2 s | 776 / 221 (70), 240 (59) | $0.0019 / $0.0020 |
| | gpt-6-luna | 1.9 / 2.0 s | 776 / 239, 238 | $0.0002 |
| production-14 | gpt-6.1-terra | 6.5 / 6.2 s | 819 / 358 (180), 378 (220) | $0.0026 / $0.0027 |
| | gpt-6-luna | 1.9 / 1.8 s | 819 / 210, 206 | $0.0002 |
| synthetic, no statistics | gpt-6.1-terra | 4.0 / 3.8 s | 730 / 185 (81), 178 (74) | $0.0017 / $0.0016 |
| | gpt-6-luna | 1.5 / 1.1 s | 730 / 133, 101 | $0.0001 |

All `status=completed`, served id equal to the requested id, each report
parsed into all six sections identically by the recording page's parser.

`generate_scouting_report()` scenarios (run 1 / run 2):

| Scenario | Result |
|---|---|
| Called exactly as `run.py` does (config from the secret, client built inside) | Terra report in 4.1 / 3.7 s |
| Primary model id does not exist | 404 `model_not_found` in 0.1 s, Luna report; 2.9 / 2.4 s total |
| Rejected parameter (`reasoning.effort="not-an-effort"`) | 400 `invalid_value` in 0.1 s, Luna report; 2.1 / 2.2 s total |
| Unresponsive primary (0.25 s request timeout on Terra only, SDK retries on) | `APITimeoutError` after the SDK's two retries, 2.1 / 2.2 s; Luna report; 4.2 / 4.4 s total |
| Every request times out (0.25 s, no retries) | both models `APITimeoutError`, no report, no exception; 0.55 / 0.53 s |

Spend for this validation: $0.128 recorded over 94 calls (live checks $0.015,
three quality runs $0.113), plus about $0.004 for the two unrecorded
entry-point calls. Requests cut off by the client timeout may also be billed
(at most about $0.02 if all were completed server-side). Prices from the model
pages on 2026-12-24: Terra $1 / $5, Luna $0.10 / $0.50 per million input /
output tokens.

## E. Independent quality review

### Findings on the migrated code (baseline)

The baseline was already clean on the mechanical checks: 22 of 22 reports, no
number or percentage absent from the data, no banned words, no "match", every
cue under 15 words. The problems were in what the data block told the model:

1. **Undefined win rate shown as 0%.** `build_rally_summary` reports
   `p1_win_rate: 0.0` when no rally had a winner (clipped by the recording or
   unknown endings). The builder passed it as "P1 rally win rate: 0%" for 24 of
   27 production recordings; the recording page already hides that tile. One
   report then flagged a conflict the input itself created: *"the rally result
   data conflicts"* (production-06, whose only rally ended on a winner by the
   player).
2. **Inflated stroke counts passed as facts.** In 22 of 27 recordings the pose
   stroke count is more than twice the ball-tracked shots (132 strokes and no
   tracked shot in 46 s), and the swing-based average rally length inherits it.
   Terra repeated them in 2 of 11 production reports, Luna in all 3:
   * *"You hit 42 forehands and 13 backhands."* (Terra, production-05: 6 tracked shots)
   * *"The recording has 4 rallies and 47 of your shots."* (Terra, production-07: 47 is the stroke count; 1 shot was tracked)
   * *"The 46-second recording contains one 132-shot rally"* and *"The recording lists 34 forehands and 41 backhands"* (Luna, production-04: no tracked shot)
   * *"contains one 78-shot rally"* (Luna, production-14, a 50-second clip)
3. **Disagreeing rally counters hidden.** The legacy `rally_count` (shown on
   the player and profile pages) disagrees with `rally_summary.total` (shown on
   the recording page) in 21 of 27 recordings, by up to 1 vs 6. The builder
   silently used one.
4. **Missing data called a small sample**, because the prompt told the model to
   do exactly that: *"The positioning sample is small, so I cannot tell where
   you tend to stand."* (Terra, synthetic case with no positioning data)
5. Smaller issues: *"Give your backhand more clearance and a deeper target
   inside the baseline"* when 11 of 19 errors were long (Terra, synthetic
   lefty); *"Give yourself more net clearance and finish crosscourt"* with no
   net errors (Luna, production-14); *"a small sample of 78 shots"* (Luna).

### Changes (`5d4157c6`)

* Win rate is N/A when no rally had a winner.
* When strokes exceed twice the tracked shots (and by at least 3), the stroke
  counts and the average rally length are left out of the data block, and a
  `DATA CHECKS` section states the disagreement with both numbers; a
  disagreement between the two rally counters is stated the same way. Rows
  without ball tracking are not checked.
* The prompt: say in one sentence in the snapshot which counts disagree and
  draw no conclusions from them; call an N/A stat not measured where a field
  depends on it, without listing the others.

A first wording ("If a stat is N/A, say it was not measured") made Terra list
unmeasured stats everywhere: "not measured" appeared 37 times in 17 reports
(10 in the final run), reports grew from 95 to 113 words, and one sentence
garbled a number: *"The rally counters disagree, reporting that same number
and 2"*. The final wording fixed both.

### Scores

| Case (ref) | Data issue | Terra before → after | Luna before → after |
|---|---|---|---|
| production-02 (`1ce6d501`) | 2-second clip; rally counters 1 vs 0 | 13 → 14 | |
| production-03 (`de4117f1`) | 10 strokes vs 3 tracked shots; rallies 2 vs 3 | 15 → 16 | |
| production-04 (`a4aabd74`) | 132 strokes vs 0 tracked shots; rallies 1 vs 3 | 13 → 14 | 11 → 14 |
| production-05 (`dd7ed798`) | 59 vs 6; rallies 2 vs 3 | 12 → 13 | |
| production-06 (`247ac7bc`) | 33 vs 1; rallies 1 vs 2; win rate 0% → N/A | 14 → 14 | |
| production-07 (`82756f4d`) | 47 vs 1; rallies 4 vs 0 | 11 → 13 | 9 → 12 |
| production-10 (`ae813d19`) | 33 vs 0; rallies 1 vs 2 | 13 → 14 | |
| production-14 (`e7231f9b`) | 53 vs 25; rallies 1 vs 6 | 15 → 16 | 10 → 13 |
| production-15 (`1852f3b3`) | left-handed; 8 vs 0; rallies 2 vs 1 | 13 → 14 | |
| production-21 (`06192e4c`) | 17 vs 1 | 15 → 14 | |
| production-25 (`de9ee5ba`) | 30 vs 14 | 16 → 16 | |
| synthetic short recording | 2 rallies, 5 shots | 15 → 16 | |
| synthetic missing summaries | counts only | 12 → 13 | |
| synthetic missing everything | no statistics | 12 → 12 | 14 → 14 |
| synthetic invalid values | NaN, negative and string inputs | 15 → 16 | |
| synthetic large recording | 90 min, 1,500 shots | 16 → 16 | |
| synthetic lefty backhand errors | 22 rallies, 78 shots | 14 → 16 | 14 → 15 |

| Mean of 16 | Factual | Interpretation | Analysis | Trends | Depth | Readability | Missing data | Contradictions | Total |
|---|---|---|---|---|---|---|---|---|---|
| Terra, production, before | 1.91 | 1.91 | 1.36 | 2.00 | 1.45 | 2.00 | 2.00 | **1.00** | 13.6 |
| Terra, production, after | 2.00 | 1.91 | 1.27 | 2.00 | 1.27 | 2.00 | 2.00 | **1.91** | 14.4 |
| Terra, synthetic, before | 2.00 | 1.83 | 1.67 | 2.00 | 0.83 | 2.00 | 1.67 | 2.00 | 14.0 |
| Terra, synthetic, after | 2.00 | 2.00 | 1.67 | 2.00 | 1.33 | 2.00 | 1.83 | 2.00 | 14.8 |
| Luna, 5 cases, before | 2.00 | 1.20 | 1.20 | 1.60 | 1.20 | 1.60 | 2.00 | **0.80** | 11.6 |
| Luna, 5 cases, after | 2.00 | 1.60 | 1.40 | 1.80 | 1.60 | 1.40 | 2.00 | **1.80** | 13.6 |

Deterministic checks, final code: 22 of 22 reports; all parsed into the six
sections the backend wrote; no number or percentage outside the data; no banned
words, "match", or em dash; every cue under 15 words; the snapshot names the
disagreeing counts in 11 of 11 flagged Terra reports and 3 of 3 Luna reports
(none before, when the input did not show them). Terra averaged
90 words (95 before), 5.3 s (p95 7.3 s), 794 / 281 tokens with 128 reasoning
(74 before), $0.0022 per report ($0.0019 before).

### Problems that remain in the final reports

* *"Serve error rate was not measured. Practice hitting serves to both
  service-box targets."* (Terra, production-05): a drill with no data behind it.
* *"You had a missed return. The rally-ending records also show shots long and
  wide."* (Terra, production-07): the two logs disagree (1 error vs 3
  rally-ending errors); "also" adds them up.
* *"No shots were recorded, so the sample is small."* and a generic cue
  (*"Recover toward the middle after each shot."*) when no statistics exist
  (Terra, synthetic). Luna handled this case better (*"Send a recording with
  tracked play."*).
* *"This 58-second recording shows you winning half of the tracked rallies."*
  (Luna, production-07): 2 decided rallies while the rally total is uncertain.
* Luna leaks "P1"/"P2" and dumps numbers; on production-14 it calls the
  tracked shots unreliable and then cites their 96% accuracy.
* Analysis is thin on the production clips (mean 1.27 of 2), because they are
  2–63 s pilot clips with at most 4 rallies; production-21 lost one concrete
  detail (which rally ended how) compared with the baseline.

### Regressions

None on the mechanical checks or the full-length synthetic cases. Costs: Terra
reasons more when data checks are present (+18% cost per report, +0.2 s mean
latency). The intermediate filler regression is fixed (above). Stored reports
are unchanged until a recording is reprocessed.

## Tests

* `python -m pytest backend/tests -q`: 193 passed, 7 skipped (baseline 176
  passed, 7 skipped; 17 new cases).
* `cd frontend/web && npm test`: 3 passed (parser unchanged; run as a check).

## Remaining risks and what was not verified

* **Deadline.** Production still runs the September deployment and its
  `gpt-4o-mini` call until someone runs `modal deploy backend/app.py` from a
  branch with this work (and the guarded-attempt changes it now depends on)
  before 2027-01-14. Not verified: the deployed code itself, beyond its deploy
  record and commit.
* Persistent 5xx and 429 responses could not be produced on demand; they are
  covered by unit tests only. Rate limits are per model, so the fallback helps
  there, but quota and billing are shared: a quota problem fails both models.
* The legacy `rally_count` still feeds the player and profile pages, so coaches
  can see two different rally totals across pages; the report now says the
  counters disagree instead of picking one. Fixing the counters belongs to the
  computer-vision work.
* The data-check thresholds (strokes over twice the tracked shots and by at
  least 3; any rally-counter difference) are heuristics. The parallel CV work
  may change what those counters mean; the tests pin the current behaviour.
* One reviewer, one generation per case per run, scores on a coarse scale; not
  a coach. Full-length behaviour rests on 6 synthetic cases.
* The SDK is not pinned within 2.x (2.43.0 locally, 2.54.0 in the container).
* Worst-case generation time with the fallback is about 4 minutes.

## Reproduce

```bash
python -m backend.eval.scouting.cases --export                    # read-only, gitignored
modal run backend/eval/scouting/verify_live.py --mode live
modal run backend/eval/scouting/verify_live.py --mode quality
```

Outputs, the anonymized export, and the per-case review notes stay in
`backend/eval/scouting/.cache/` (gitignored); see `backend/eval/scouting/README.md`.
