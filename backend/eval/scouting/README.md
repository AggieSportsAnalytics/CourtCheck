# Scouting-report evaluation

Compares scouting-report models on the same recording data. Use it before
changing `DEFAULT_SCOUTING_MODEL` / `SCOUTING_REPORT_MODEL`; the 2026-12-23
results are in `docs/2026-12-23-scouting-model-evaluation.md`.

```bash
# 1. Export production cases (read-only; needs backend/.env with the service-role key).
#    Written to backend/eval/scouting/.cache/, which is gitignored: the repository is public.
python -m backend.eval.scouting.cases --export

# 2. Generate and judge. The OpenAI key lives in the Modal secret "openai-secrets", so the
#    run happens in an ephemeral Modal container (nothing is deployed; ~3 minutes, ~$1):
modal run backend/eval/scouting/modal_app.py
#    Options: --variants a,b  --repeats N  --judged a,b  --out path.json
#    With OPENAI_API_KEY set locally instead: python -m backend.eval.scouting.modal_app --local

# 3. Score: rule checks, the recording page's own parser (Node), latency, tokens, cost, judge.
python -m backend.eval.scouting.summarize
```

Add a candidate by adding a `Variant` in `harness.py` (and its price to
`PRICES`). The `legacy-gpt-4o-mini` and `gpt-4o-mini-structured` variants are
no longer in the default run: OpenAI shuts that model down on 2027-01-14. Pass
them with `--variants` while it is still served; the stored GPT-4o-mini reports
in the export remain the baseline after that. Synthetic edge cases live in
`cases.py`.

## Live check of the production path

`verify_live.py` exercises the exact production request (builder, schema,
`ScoutingModelConfig` as resolved under the `openai-secrets` secret) through
the production OpenAI account, in an ephemeral Modal app (Python 3.10, like
the worker). It records request parameters, the model id the API served,
status, latency, tokens and cost for every call, and parses every report with
the recording page's parser. Results go to `.cache/` (gitignored).

```bash
# Effective config and overrides, model availability (shutdown_date), primary and
# fallback on three cases, the pipeline entry point, and the fallback forced by an
# unknown model id, a rejected parameter, an unresponsive primary, and all-timeouts.
modal run backend/eval/scouting/verify_live.py --mode live       # ~14 calls, ~$0.01

# Reports for manual review: 11 production + 6 synthetic cases on the primary,
# 5 of them also on the fallback model (--cases / --luna to change).
modal run backend/eval/scouting/verify_live.py --mode quality    # ~22 calls, ~$0.04
```

The 2026-12-24 results and the review rubric are in
`docs/2026-12-24-scouting-validation.md`.
