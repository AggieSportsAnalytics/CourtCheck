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
`PRICES`). The `legacy-gpt-4o-mini` and `gpt-4o-mini-structured` variants stop
working when OpenAI shuts that model down on 2027-01-14; drop them with
`--variants`. Synthetic edge cases live in `cases.py`.
