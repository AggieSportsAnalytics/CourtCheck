# Production-readiness sprint — 2026-12-24

Branch: `feature/courtcheck-production-readiness`, created from `anik` (the
Sprint 6 baseline, unchanged). Nothing was pushed, merged into `main`, or
deployed. Companion documents:
[CV accuracy investigation](2026-12-24-cv-accuracy-investigation.md),
[scouting-report validation](2026-12-24-scouting-validation.md),
[Sprint 6 audit with status update](2026-12-23-technical-audit.md),
[database runbook](../supabase/README.md).

## Summary

| Area | Result |
|---|---|
| Storage race | **Fixed.** Every processing run writes to its own folder; the database refuses result paths outside the completing run's folder. |
| Production database | **Not migrated (blocked).** The Supabase CLI needs the project owner's `supabase login`; no other credential for schema changes was available. The exact procedure was rehearsed on a copy of production and is ready to run. |
| Audit rows, recordings, accounts | Untouched in production. In rehearsal: all 8,663 audit rows (including the 7,402 progress-only rows) and all 43 recordings preserved; account-deletion outcomes identical before and after. |
| AI | `gpt-6.1-terra`, fallback `gpt-6-luna`, both verified live on the production OpenAI account. **Production Modal still calls `gpt-4o-mini`; deploy before 2027-01-14.** |
| CV | 132 strokes were swing-detector noise. Four fixes; on 38 hand-labelled contacts, stroke precision 32% → 71%, recall 100% → 92%. Court and camera problems remain. |
| End-to-end | The whole workflow (browser → Next.js API → Supabase → worker → pipeline → database → page) ran on a local stack: all 20 steps pass on the integrated branch. The pipeline and scouting report also ran on a Modal A10G with the production image. |
| Long recordings | **Fixed in code.** Measured on the A10G, processing takes about 4.7× the video's length at 30 fps, so the 30-minute GPU timeout failed every recording over about 6 minutes, although uploads up to 15 minutes are accepted. The timeout is now 3 hours. |
| Quality gates | Lint 24 errors → 0; npm advisories 2 → 0; CI now gates on ESLint, Ruff, and Conventional Commits; 7 skipped tests explained (private footage). |

## Execution plan and dependencies

1. Audit and read-only production baseline → everything else.
2. Storage isolation (needs 1) → database review and migration rehearsal (the
   new migration joins the pending set) → production migration (blocked).
3. Asynchronous processing (needs 2: the claim/attempt contract).
4. Scouting validation, CV investigation, frontend lint: independent of 2–3,
   run in parallel in separate worktrees.
5. End-to-end tests (need 2, 3, and a local stack) → fixes they exposed.
6. Engineering standards, tech-debt clean-up, documentation (need 2–5 settled)
   → final gates on the integrated branch.

## A. Database

**Changed (repository):**

- New migration `20261224000000_processing_run_storage.sql` (+ rollback):
  `complete_match_processing` accepts only result paths inside the completing
  attempt's folder (`<match id>/runs/<attempt id>/<file>`), error `22023`
  otherwise.
- `20261223000000_matches_integrity.sql` no longer changes foreign keys; it
  prints a NOTICE for each one it leaves unchanged. The baseline gives
  `matches.user_id` no foreign key, like every earlier migration (production's
  actual definitions could not be read through the REST API; section 03 of
  the inspection query shows them before anything is applied).
- `20261223000002_maintenance.sql` no longer contains
  `purge_audit_telemetry_noise` (audit rows are kept by decision).
- Tests: `supabase/tests/run_db_tests.sh` now compares foreign keys, an
  account-deletion probe (`harness/account_deletion_probe.sql`), and every
  audit row byte for byte before and after the migrations and a maintenance
  run; assertion T5b covers per-run paths.
- `supabase/ops/inspect_production.sql`: one read-only query (sections 01–10:
  server and extensions, migration history, foreign keys, constraints,
  columns, RLS and policies, functions and cron jobs, row counts and orphans,
  audit rows, Storage objects and policies) to diff production before and
  after.
- `rehearse_on_production_copy.py --supabase-db-url` replays the exact CLI
  procedure (repair → dry run → push → verify) on a disposable Supabase stack
  loaded with an anonymized copy of production.

**Was production migrated?** No. `supabase login` cannot be performed by an
agent (the CLI requires the account owner, interactively), the project has no
stored access token or database password here, and the SQL editor needs a
dashboard session. Production was only read (service-role REST reads and
anonymous probes).

**Versions to apply** (in order, after recording the 20 legacy versions
`20260401000000` … `20260914000000` as applied with `supabase migration repair`):
`20261223000000`, `20261223000001`, `20261223000002`, `20261224000000`.
`20260910000000` must be recorded, not run (running it could change
account-deletion behavior). Procedure: `supabase/README.md`, "Applying
migrations to production".

**History reconciliation.** Production has no migration-history table (legacy
files were applied by hand). In the rehearsal the repair step recorded the
20 legacy versions, the dry run listed exactly the 4 pending files, the push
applied them, and `migration list` showed every version applied.

**Schema verification.** Passed in rehearsal (`check_schema`: no drift;
inspection diff: only the intended changes). Production: pending. Scheduled
clean-up: on a local Supabase stack with every migration applied,
`courtcheck-maintenance` runs every 15 minutes through `pg_cron`, and every run
during testing succeeded.

**7,402 audit rows.** Production unchanged (read-only count on 2026-12-24:
8,663 rows, 7,402 progress-only). In rehearsal every row survived the
migrations and the first maintenance run byte for byte; nothing in the
repository deletes audit rows any more.

**Existing recordings.** Production unchanged (43 rows: 27 done, 10 pending,
3 processing, 3 failed; 0 orphaned recordings or players). In rehearsal all 43
were preserved; the first maintenance run marks the 3 stuck `processing` and
10 abandoned `pending` rows `failed` with a message (no data deleted).

**Account deletion.** Unchanged: no migration touches a foreign key. Current
behavior (no app feature; Dashboard deletion only): the coach's players are
deleted; if any recording is tagged with one of them the deletion fails
(3 of 37 data-owning accounts); otherwise the recordings stay, orphaned, with
their Storage files. Options and their consequences: `supabase/README.md`,
"Account deletion".

> **Correction (production activation, 2026-12-24 16:30 PST).** Two of the
> assumptions above were wrong about production, and both were found by the
> read-only checks before anything was applied:
> - Production did have a migration history: 4 entries recorded through the
>   dashboard on 2026-05-21, the same SQL as `20260520000000` and
>   `20260521000000`–`02`. With the owner's approval they were marked reverted
>   before the 20 legacy versions were recorded.
> - Production has a foreign key no repository migration creates:
>   `matches.user_id → auth.users` (`runs_user_id_fkey`, no `ON DELETE` rule).
>   Deleting any coach who owns recordings therefore **fails**; recordings are
>   never orphaned. A rehearsal with production's real foreign keys
>   (26 accounts blocked, 13 deleted) gave identical results before and after
>   the migrations, and the migration left all three foreign keys unchanged.
>
> Details: `docs/2026-12-production-activation-report.md` and
> `supabase/README.md`, "Account deletion".

## B. Storage

**Race fixed.** Before, every run wrote `results/<match id>/processed.mp4`, so a
run superseded during its upload could overwrite the newer run's video.

How it works now:

1. Each run (processing attempt) uploads only to
   `results/<match id>/runs/<attempt id>/` (`backend/pipeline/artifacts.py`).
2. `backend/pipeline/publish.py` uploads, reads the paths the row references
   now, then calls `complete_match_processing` guarded by the attempt id. The
   database rejects paths outside that attempt's folder.
3. Only after the database accepts the run are the replaced run's files
   deleted. If the run is superseded or fails at any point, it deletes its own
   folder, except files the row references (a lost response after success).
4. Recording and player deletion remove every file the recording owns,
   including all run folders (`frontend/web/lib/storage/recordingFiles.ts`);
   `cleanup_storage` sweeps unreferenced result files older than a day and
   never touches an in-flight run's folder.
5. Existing recordings keep their legacy paths (`<match id>/processed.mp4`);
   they play unchanged and move to a run folder when reprocessed.

Tests: `backend/tests/test_publish_run.py` (concurrent runs, delayed upload
completion, reprocess during upload, failed upload, superseded run, lost
response, path references; verified to fail when the guard is removed), SQL
assertion T5b, the PostgREST contract test, frontend clean-up tests, and the
end-to-end steps "results saved under its own folder", "reprocessing deletes
the previous run's files", "legacy recording plays then reprocesses cleanly".

## C. AI

- **Model:** `gpt-6.1-terra` (reasoning effort `low`) through the Responses
  API with strict Structured Outputs; fallback `gpt-6-luna`, asked once when
  the primary gives no report. Configured only in `backend/pipeline/config.py`.
  No active code path uses a GPT-4-series model; they remain only in the
  evaluation tools (as comparison baselines), comments, and tests.
- **Accessibility:** verified live through the production `openai-secrets`
  Modal secret: both models answer valid strict JSON that the recording page
  parses (Terra: about 5 s per report, p95 7.3 s, about $0.002).
- **Fallback:** proven live for an unknown model (404), a rejected parameter
  (400), and timeouts; when everything fails, no report and no exception (the
  recording still completes).
- **Quality:** independent rubric review on 11 production-derived and 6
  synthetic cases: Terra 14.4/16 (production) and 14.8/16 (synthetic). The
  review found the models repeating contradictory CV counts as facts ("one
  132-shot rally"); the report input now names contradictions instead of
  stating them (`5d4157c6`), and all flagged reports name them. No
  regressions on mechanical checks. Remaining weaknesses: thin analysis on
  very short clips, an occasional drill suggestion without data behind it.
- **End to end:** on the A10G run, the report was written by
  `gpt-6.1-terra`.
- **Deadline:** production Modal is still the 2026-09-14 deployment calling
  `gpt-4o-mini`. Without a deploy, new recordings stop getting reports on
  2027-01-14 (processing still succeeds).

## D. Computer vision

**Cause of the 132 strokes** (`482cfee0`, 46 s): the swing detector, not the
models. Pose runs every 3rd frame but wrist speed was measured as if per frame,
so the trigger fired at a third of its intended speed; the minimum gap between
swings was 15 frames (0.25 s at 60 fps); wrists were barely visible in that
framing; and in July nothing gated the swings. A wrong court homography also
zeroed the bounces and shots, and the rally count came from a different signal
than the rally summary. The scouting report repeated the number.

**Accuracy (38 hand-labelled near-player contacts, 3 recordings):**

| | Strokes counted | Real | Duplicates | False | Missed |
|---|---|---|---|---|---|
| Before | 118 | 38 | 47 | 33 | 0 |
| After | 49 | 35 | 6 | 8 | 3 |

**Implemented** (each with regression tests): swing speed per frame across
sparse pose, rescaled to 30 fps, swings at least 0.8 s apart (`7a5654c7`);
strokes counted when no homography exists (`6c967bff`); `rally_count` equals
the rallies built and gated-out swings stay out of rallies (`ad3f88e2`); court
detection picks the startup frame whose keypoints fit a court (`16d4a347`).
Also `bcfe9d58`: player detection uses FP16 only on CUDA (on CPUs it made
runs hundreds of times slower).

**Remaining limitations:** camera identification matched none of the
recordings examined, so runs rely on a filename hint or court detection; the
new UC Davis camera angle has no calibration and its court is misplaced
(bounces, in/out, positions unreliable there); the far player is often not
found; some bounces are racket contacts; thresholds are not tuned on a
labelled set; stored values of older recordings (21 of 27 with mismatched
rally counts) stay until reprocessed. Recommended next steps are in the CV
investigation.

## E. Application reliability

**End-to-end suite** (`frontend/web/scripts/e2e/`, Playwright on a local
Supabase stack, Next.js production build, the GPU job's code on the CPU).
Final run on the integrated branch, 2026-12-24:

| Step | Result |
|---|---|
| Sign-up through the UI, onboarding | Pass |
| Add a roster player | Pass |
| Upload to Storage; processing run claimed | Pass |
| Second start while processing refused (409; no duplicate GPU run) | Pass |
| Page refresh during processing keeps live progress | Pass |
| Run completes (276 s on the CPU); results only in its own run folder | Pass |
| Recording page: signed video plays, statistics, report section | Pass |
| Revisit from the recordings list | Pass |
| Reprocess: new attempt; previous run's files deleted | Pass |
| Another coach: 404/403 from the API, RLS hides the row, Storage refuses | Pass |
| Upload failure (Storage 500): no processing run; coach told | Pass |
| Non-video file refused by the upload page | Pass |
| Non-video file sent through the API: run fails with a coach-readable message | Pass (failed in the previous run; fixed by `db32f559`) |
| Clip with no rally (6 s lead-in to a point) completes and renders | Pass |
| Recording from before per-run storage plays, then reprocesses into a run folder | Pass |
| Recordings list shows every state | Pass |
| Delete a recording: row and every file removed | Pass |
| Delete a player: their recordings and files removed | Pass |
| Revoked session: API 401; pages send the visitor to sign-in | Pass |
| No unexpected browser console errors | Pass |

Local runs had no OpenAI key, so they exercised the "No report was
generated" path; the A10G run below exercised the report.

**GPU:** `backend/tools/gpu_smoke.py` ran the integrated pipeline on a Modal
A10G with the production image (torch 2.14.1+cu130, CUDA) on the 15-second
end-to-end clip (449 frames): done in 83.5 s; ball tracked in 297 of 449
frames; 4 valid bounces; strokes FH 1 / BH 2 / Serve 2 (the Sprint 6 code gave
3 / 4 / 7 on the same clip); rally count 1, equal to the rally summary (2
against 1 before); scouting report written by `gpt-6.1-terra` in 7.1 s; video
encoded with the libx264 fallback (NVENC unavailable in the image).
**Asynchronous dispatch:** with `modal serve`, the new `process_video`
endpoint answered 401 (wrong secret), 400 (bad payload), and 202 (valid), and
the queued GPU job started. Failed jobs and reprocessing were tested end to
end (above).

**Long recordings:** a 2-minute 1080p clip (the end-to-end clip looped) took
567 s on the A10G: 4.7× real time, with tracking (Pass 1) at about 8.6 frames
per second. The GPU job's 30-minute timeout therefore failed every recording
longer than about 6 minutes at 30 fps (3 minutes at 60 fps), while the upload
page accepts 15 minutes; production has only recordings of 63 s or less so
far. The timeout is now 3 hours (`fbe9c233`), enough for 15 minutes at 60 fps
(about 2.4 hours), and the pages say "about 5 to 10 minutes per minute of
video" instead of "about 15 minutes" (`c701cecb`). A 15-minute recording uses
about 1.2 (30 fps) to 2.4 (60 fps) A10G-hours. If that is too slow or costly,
profile Pass 1 or lower the upload cap (a product decision). The local
end-to-end run predates these two commits; they change only the Modal
timeout, comments, and page copy (checked by lint, types, tests, and build).

**Fixes this testing produced:** FP16 on CPU (above); the CSP blocked any
Supabase origin other than `*.supabase.co` (`ba7b1c12`); a finished recording
whose summary columns still held the default `{}` crashed the recording page
(`9ef57718`); an upload that is not a readable video was processed on 0
frames, stored with the original bytes as its "processed" video, and marked
done with zero statistics; it now fails with "This file could not be read as
a video. Upload the original recording (MP4 or MOV) and try again."
(`db32f559`).

Not tested: Google sign-in, email delivery, the deployed Vercel and Modal
apps, mobile layouts beyond the default viewport.

## F. Security and engineering quality

- **Vulnerabilities:** `npm audit` 2 moderate → 0 (removed the unused
  `@tailwindcss/typography`; no downgrade). `pip-audit`: one Pillow advisory
  (CVE-2026-137940, `ImageMath`) has no fixed release and does not apply (the
  code never calls `ImageMath`); accepted in the weekly scan with that reason.
- **Verified:** anonymous requests read 0 rows from every table and list no
  Storage objects; the anonymous OpenAPI schema is refused; another coach gets
  404/403 from every recording endpoint, RLS hides the row, and Storage
  refuses the download (end to end); the service-role key is used only in
  server code; signed video URLs last 1 hour and are issued after the owner
  check; `/api/proxy-image` requires a session and allows only https on an
  allowlist with a size cap; no secrets in tracked files (gitleaks).
- **Lint:** 24 errors / 21 warnings → 0 errors / 4 warnings (`<img>` hints);
  CI gates on ESLint, Ruff (syntax errors and undefined names), and
  Conventional Commits.
- **Skipped tests:** the same 7, all in `test_player_tracking.py`; they need
  `backend/calibration_frames/videos/test2.mov`, private footage that is not
  in git or on this machine. Real-footage coverage comes from the end-to-end
  and A10G runs.
- **Dead code:** `/api/heatmaps/latest` (unused) removed.
- **Standards:** `CONTRIBUTING.md` (branches, Conventional Commits, review,
  testing, types, errors, security, migrations, API design, docs, Definition
  of Done). `AGENTS.md`, `CLAUDE.md`, and `.github/copilot-instructions.md`
  point to it; pre-commit hooks (secrets scan, Ruff, whitespace,
  commit-message check; `pre-commit install` once per clone) and CI enforce it.
- **Credential note:** during this sprint the Modal API token in
  `~/.modal.toml` was printed into this session's local tool output while
  inspecting the Modal configuration. It was not committed or sent anywhere
  else; rotating it (`modal token new`) is recommended.

## G. Production readiness

| Area | Assessment |
|---|---|
| Database | Ready to migrate: procedure rehearsed on a copy of production, non-destructive, rollback tested. **Blocked** on the owner's `supabase login`. |
| Backend | Ready to deploy after the database: guarded writes, per-run storage, async dispatch, input validation, a timeout sized for 15-minute recordings, GPU runs verified. |
| Frontend | Ready to deploy after the database: build, lint, types, tests, end to end on a local stack. |
| AI | Ready; must reach production through the Modal deploy before 2027-01-14. |
| CV | Usable for MVP testing with caveats: stroke counts are approximate (precision 71% on the labelled set), and court-space statistics (bounces in/out, shot map, positions) are wrong whenever court detection misplaces the court, as on the new UC Davis camera angle. |
| Security | No unaddressed advisory (the dependency scan's accepted exceptions are documented in `.github/workflows/dep-scan.yml`); rotate the Modal token. |

**Remaining blockers, in order:**

1. Owner runs `supabase login`, then the runbook in `supabase/README.md`
   (repair → dry run → push → verify).
2. Review and merge `feature/courtcheck-production-readiness` into `main`
   (Vercel deploys `main`; merge only after step 1).
3. `modal deploy backend/app.py` after Vercel, **before 2027-01-14** (check the
   candidate with `gpu_smoke.py` first). The new worker needs the new database
   functions, so it cannot go out before step 1. If step 1 cannot happen in
   time, the fallback is a one-off deploy of `main` with only its scouting
   model call changed (not prepared in this sprint; the deployed version also
   contains changes that were never committed, so compare before deploying).
4. Product decisions: account-deletion policy; whether to reprocess or backfill
   older recordings; calibrating the new camera angle before coaches rely on
   court-position statistics; whether up to 2.4 GPU-hours per 15-minute
   recording is acceptable or the upload cap should be lower; the static
   landing page still promises results "in about 15 minutes".

## H. Git status

- **Original branch:** `anik` at `df48f98d`, unchanged.
- **Integration branch:** `feature/courtcheck-production-readiness`, created
  from `anik`; every branch below was merged into it locally with `--no-ff`
  after review and tests. Nothing was pushed; `main` is untouched.
- **Feature branches** (all kept; commits listed oldest first):
  - `fix/storage-run-isolation`: `9c9baf41` feat(db): accept only per-run
    result paths when completing a processing run · `75cb1df6` fix(storage):
    isolate video uploads by processing run · `c2bff078` fix(api): delete
    every stored file when a recording or player is deleted · `be38b918`
    feat(tools): sweep result files a recording no longer references ·
    `e4ea7896` docs(storage): document the per-run results layout
  - `fix/database-migration`: `feab5058` fix(db): leave account deletion
    unchanged in the pending migrations · `96c5d650` fix(db): keep every audit
    row by removing the audit purge function · `cdb07e93` feat(db): add a
    read-only production inspection query · `15f6ca66` test(db): prove the
    migrations keep account deletion and audit history intact · `a933a039`
    docs(db): document history reconciliation, account deletion, and audit
    retention · `918ccb23` chore(repo): ignore Supabase CLI local state ·
    `962fc32a` feat(db): include Storage object policies in the production
    inspection
  - `feat/async-processing`: `cf073d65` feat(processing): queue GPU jobs from
    a lightweight webhook · `dcfa0d5a` fix(api): fail an attempt as soon as its
    GPU job could not be queued · `6395fac7` docs(processing): describe the
    webhook and GPU job split and the deploy order
  - `fix/scouting-validation`: `460b44ff` fix(scouting): end every report
    section on sentence punctuation · `87fbf50c` feat(scouting): fall back to
    gpt-6-luna once when the primary model gives no report · `5d4157c6`
    fix(scouting): stop the report from citing contradictory or misleading
    counts · `b7b0104c` test(eval): add a live check of the production
    scouting path · `9197c002` docs(scouting): record the 2026-12-24
    validation of the model migration · `81a0de72` style(repo): apply the
    end-of-file and whitespace hooks to touched files
  - `fix/frontend-lint`: `b6fcc165` style(web): escape apostrophes in JSX
    text · `54b01315` fix(web): stop calling setState synchronously in effects
    · `44e0c384` fix(web): stop reading and writing refs during render ·
    `b346d3fd` fix(web): seek the video through videoRef.current in
    BouncePanel · `5d069b68` chore(web): remove unused no-console disable
    directives · `293c6075` style(web): name the default-exported audit check
    functions · `facff6fb` perf(web): memoize the dashboard's players and
    recordings fallbacks
  - `fix/recording-summary-defaults`: `9ef57718` fix(web): treat empty
    recording summaries as missing
  - `chore/tech-debt-cleanup`: `f596fa4e` refactor(api): remove the unused
    /api/heatmaps/latest route · `d8c4b747` build(deps): remove the unused
    @tailwindcss/typography plugin · `5ffc770b` ci(deps): accept the
    non-applicable Pillow ImageMath advisory in pip-audit
  - `chore/engineering-standards`: `86b33ef0` docs(repo): add CONTRIBUTING.md
    with the engineering standards · `74d0eaa7` docs(repo): point every
    coding-agent instruction file at CONTRIBUTING.md · `a3cb48e8` ci: gate
    pull requests on ESLint, Ruff, and Conventional Commits · `a62fc8d0`
    chore(repo): check commit messages and Python syntax in pre-commit
  - `fix/cv-stroke-detection`: `7a5654c7` fix(swing): measure wrist speed per
    frame across sparse pose and 60 fps · `6c967bff` fix(pipeline): count
    strokes when no court homography is found · `ad3f88e2` fix(rallies): store
    the rally count the rallies were built from · `16d4a347` fix(court): pick
    the startup frame whose keypoints fit a court · `c369b85e` docs: add the CV
    accuracy investigation of stroke, rally and court outputs
  - `fix/pipeline-input-validation`: `db32f559` fix(pipeline): fail runs whose
    upload is not a readable video
  - `test/end-to-end-pipeline`: `bcfe9d58` fix(cv): run player detection in
    FP16 only on the GPU · `ba7b1c12` fix(web): allow the configured Supabase
    origin in the CSP · `e0539642` chore(db): add the local Supabase stack
    configuration · `704950a4` feat(tools): add a local worker and a Modal GPU
    smoke run · `c2ca996d` test(e2e): add the local end-to-end workflow suite
  - `docs/deployment-guide`: `2fed682b` docs(readme): document the local
    stack, per-run storage and current CV limits · `88007a2e` docs(agents):
    list the run-publishing modules and local tooling in CLAUDE.md ·
    `2de5a09a` docs(audit): record which audit findings changed on 2026-12-24
    · `fd3cf7ef` docs(dev): point the local stack files at README "Local
    development setup" · `25a437d4` docs(deployment): add the
    production-readiness sprint report
  - `fix/long-recording-timeout`: `fbe9c233` fix(processing): size the GPU job
    timeout for the 15-minute upload cap · `c701cecb` fix(web): state
    processing time per minute of video · and the commit adding the
    long-recording findings to this report
  - Directly on the integration branch: `4281995c` style(cv): drop the extra
    blank line at the end of player_tracker.py (one-line hook fix)

- **Commits:** 56 non-merge commits, plus the merge commits (one `--no-ff`
  merge per branch, and merges that brought the integration branch into the
  end-to-end and docs branches while they were open).
- **Files changed** (`git diff --stat anik..feature/courtcheck-production-readiness`):
  115 files, 6,118 insertions, 794 deletions.
- **Conventional Commits:** every commit on the branch matches
  `<type>(<scope>): <description>` (the CI check passes on `anik..HEAD`).
- **Final test status** (integrated branch):

| Check | Result |
|---|---|
| Backend `python -m pytest backend/tests -q` | 242 passed, 7 skipped (baseline 176 / 7) |
| `ruff check backend supabase` | Pass |
| `supabase/tests/run_db_tests.sh` | Pass (migrations, RLS, state machine, concurrency, per-run paths, account-deletion probe, audit rows, rollback) |
| `supabase/tests/postgrest_contract.py` (PostgREST 16.8) | Pass |
| `rehearse_on_production_copy.py` (read-only copy of production) | Pass: 43 recordings unchanged, account deletion identical (36 deleted, 3 blocked), 8,663 audit rows kept, rollback clean |
| Frontend `npm run lint` / `typecheck` / `test` / `build` | 0 errors (4 warnings) / pass / 14 of 14 / pass |
| `npm audit` / `pip-audit` (CI configuration) | 0 / 0 (1 documented exception) |
| `pre-commit run --from-ref anik --to-ref HEAD` | Pass |
| Conventional Commits check (CI pattern) on `anik..HEAD` | Pass |
| End-to-end suite (local stack) | 20 of 20 steps pass (run before `fbe9c233` and `c701cecb`; see section E) |
| A10G smoke runs (`gpu_smoke.py`) | Pass: 15-second clip in 83.5 s, 2-minute clip in 567 s |

- **Uncommitted changes:** none.
- **Production database:** not migrated; four migrations pending (section A).
- **Remaining deployment requirements:** section G, "Remaining blockers".
