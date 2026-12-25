# CourtCheck Technical Audit — 2026-12-23

Scope: the whole repository (Next.js app, Modal/CV pipeline, Supabase schema and
migrations, GPT integration, CI, docs) plus **read-only** inspection of the
production Supabase project (PostgREST OpenAPI schema, row counts, anon-key RLS
probes, Storage listings). No production data was modified during the audit.

Evidence conventions: *Verified* means reproduced from code, from the production
schema/data, or from a tool run in this session. *Suspected* means the mechanism
is visible in code but the production state could not be observed (PostgREST does
not expose `pg_constraint`, `pg_policies`, or `pg_indexes`). Identifiers and
personal data are omitted on purpose; this repository is public.

## Summary

The previously identified database weakness is real and larger than the symptom
that surfaced it. Copilot's review of PR #82 flagged that the stuck-job reaper had
to use `matches.created_at` because no per-attempt timestamp exists; the PR
deferred "`matches` baseline migration (C1)" and "`player_id` FK (M2)". The root
cause behind all three is the same:

> `public.matches` — the table that holds every recording, its processing job,
> and its results — was created and evolved by hand in the Supabase dashboard.
> It has no baseline migration, no recorded migration history, no state
> constraints, no attempt identity for processing runs, and no deletion policy
> on its foreign keys. The application compensates with read-modify-write state
> changes, unconditional writes, and "column may not exist" fallbacks, which hide
> drift instead of preventing it.

Production evidence: 3 rows wedged in `processing` for 62–66 days, 10 abandoned
`pending` rows (32–66 days, no uploaded video), a migration from September that
was never applied (camera identification has silently written nothing since),
and a column whose type differs from the repository (`notes`).

## Prioritized findings

Severity: **Critical** (active exposure or integrity failure), **High** (likely
production failure, wrong data, or a hard deadline), **Medium** (bounded
reliability/maintainability impact), **Low** (hygiene).

### Verified

| ID | Deficiency | Root cause | Affected components | Severity | Proposed resolution | Migration? | Risk of fixing |
|---|---|---|---|---|---|---|---|
| DB-1 | **`matches` is not under version control; production has drifted from the repo.** No migration creates `public.matches`; every migration only `ALTER`s it. Production `matches.notes` is `text` while `20260422_add_notes.sql` declares `jsonb` (the `ADD COLUMN IF NOT EXISTS` was a no-op). `20260914_add_camera_id.sql` was never applied: `camera_id`/`camera_match` do not exist, so the camera decision from #91 has been silently dropped on every run (`_record_camera_match` swallows the error). Migration files cannot be replayed: versions collide (`20260422` ×3, `20260513` ×5, `20260521` ×3), `20260521_onboarding.sql` sorts before the migration that creates the column it reads, `20260520_rls_hardening.sql` revokes on a function no migration creates, and no migration creates the Storage buckets. | Dashboard-first schema management; migrations applied by hand in the SQL editor with no tracking. | Supabase, `backend/pipeline/run.py`, six API routes with drift fallbacks | **Critical** | Back-dated idempotent baseline for `matches` + buckets; rename migrations to unique ordered versions; an integrity migration that converges production (adds missing columns, converts `notes` losslessly); a read-only remote schema check tool; remove drift fallbacks once the baseline is applied. | Yes | Low. All statements are idempotent and additive except the `notes` type change (lossless, guarded cast; reversible). |
| DB-2 | **Processing runs have no identity, no attempt timestamps, and no atomic transitions** (the PR #82 finding). The reaper keys off `created_at`, so reprocessed rows can never be recovered and first runs are judged by upload time. `trigger-process` reads `status` and later writes `processing` unconditionally — two concurrent requests both start a GPU run on the same row and storage keys. Every pipeline write filters only on `id`, so a stale run can overwrite a newer one (its failure handler can flip a `done` row to `failed` with progress 0). The "20 jobs/hour" limit counts rows by `created_at`, so reprocess is unlimited. The reaper and lifecycle tools exist but are never scheduled: 3 rows have been `processing` for 62–66 days and 10 `pending` rows without an uploaded video have sat for 32–66 days. | The job is embedded in the recording row as freely mutable columns; transitions are client-side read-modify-write. | `trigger-process` route, `backend/app.py`, `run.py`, reaper tool | **High** | Attempt columns (`processing_attempt_id`, `processing_started_at`, `processing_heartbeat_at`, `processing_finished_at`, `processing_attempts`) and service-role-only RPCs for every transition (claim, progress/heartbeat, complete, fail, reap stale, expire pending), each guarded by the attempt id. Workers stop when superseded. Scheduled maintenance via `pg_cron` when available. | Yes | Medium: deployment order matters (migration → Vercel → Modal). Old code keeps working after the migration because it is additive. |
| DB-3 | **Results are committed with ~9 separate UPDATEs, most wrapped in `except: pass`.** A failure between writes leaves a row mixing two runs; a swallowed error marks a run `done` with missing shots or summaries. | Same as DB-1: writes were split so a missing column would not fail the run. | `run.py` result persistence | **High** | One `complete_match_processing` RPC that writes every result column and `status='done'` in a single statement, guarded by the attempt id. | Yes (part of DB-2) | Low. |
| DB-4 | **`matches.player_id` FK has no deletion rule (`NO ACTION`).** Deleting a player is only possible because the API first deletes the player's recordings, then Storage objects, then the player, in separate calls (no transaction; a new upload in between makes the final delete fail after recordings are gone). | FK created without an `ON DELETE` policy; the policy was then implemented in application code (comment at `players/[id]/route.ts`). | `players/[id]` DELETE, account deletion | **High** | FK `ON DELETE SET NULL` (deleting a player never implicitly destroys recordings) plus a transactional `delete_player` RPC that implements the explicit "delete player and recordings" choice and returns Storage paths for cleanup. | Yes | Low. Existing data has no dangling references (verified). |
| DB-5 | **Audit trigger write amplification; no retention anywhere.** `audit_log` holds 8,663 rows, 8,181 of them `matches` UPDATEs. In a 200-row sample of recent ones, 164 changed only `progress`, 13 only progress+stage, 4 only stage, and 8 changed nothing — ~94% telemetry or no-ops, each storing the full old and new row (~6 KiB average). `rate_limit_events` has 2,521 rows going back to May; `rate_limit_prune()` is never called. | The trigger logs every UPDATE including progress ticks (~90 per run); pruning was left to a cron that was never created. | Supabase storage/size, audit usefulness | **Medium** | Skip telemetry-only and no-op updates in the trigger; scheduled pruning of rate-limit events (the documented 24 h policy); an opt-in function to purge existing telemetry noise from `audit_log`. | Yes | Low. Purging existing audit rows is irreversible and is therefore **not** run by the migration. |
| DB-6 | **`matches` RLS policies are not in version control, and the API will sign any Storage path stored on a row.** Anon probes return 0 rows on every table (RLS is on). The app reads and writes `matches` only through the service role, so it needs no authenticated-role policy. The policies that exist in production cannot be read through PostgREST (see S-2). | Policies created outside migrations; no DB invariant that artifact paths belong to the row. | Supabase RLS, recordings API routes | **High** | Canonicalize `matches` policies (back up existing ones, drop them, create an owner-only `SELECT`); `CHECK` constraints that every artifact path starts with the row's own id. | Yes | Low: the app does not use the policies; the backup table makes the change reversible. |
| AI-1 | **`gpt-4o-mini` is hard-coded and retires on 2027-01-14.** OpenAI's deprecations page lists `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `gpt-4.1-mini` → `gpt-6-luna`. The call uses Chat Completions with `max_tokens=500` and `temperature=0.3`; GPT-6 models reject `temperature` unless reasoning effort is `none`, and reasoning tokens count against the output cap, so a rename alone can fail or return truncated output. No timeout or retry policy is set, all exceptions are swallowed, the model id is not configurable, and the free-text output is split into sections by a frontend regex. | Single inline call site without configuration or validation. | `run.py:generate_scouting_report`, `requirements.txt` (`openai` unpinned), README | **High** (deadline) | Centralized, env-overridable model configuration; Responses API with strict Structured Outputs for the six sections; bounded timeout/retries; validation; deterministic rendering to the existing stored text format; evaluation against production-derived data. | No | Medium: output quality must be evaluated, not assumed. |
| SEC-1 | **Vulnerable frontend dependencies.** `npm audit --omit=dev` today: `next@16.3.8` **critical** (unauthenticated RCE advisories GHSA-2464-fhr4-w9xw and GHSA-673q-mjm6-r5xr, HttpOnly cookie exposure, cache leaks; fixed in 16.5.3), plus high-severity `sharp`, `source-map-js` (transitive) and `zod` 3 (direct). `zod`, `@hookform/resolvers`, and `react-hook-form` are not imported anywhere. The dep-scan workflow has no schedule, so new advisories surface only on the next push. | Advisories published after the last merge; unused dependencies kept. | Vercel deployment | **Critical** | Upgrade `next` within 16.x, `npm audit fix` for transitive packages, remove the three unused packages, add a weekly schedule to dep-scan. | No | Low–medium: framework minor upgrade; verify typecheck + production build. |
| CI-1 | **No CI job runs the backend tests, the frontend typecheck, or the production build.** Only CodeQL, dependency, and secret scans run. | Never added. | `.github/workflows` | **High** | Add a CI workflow (backend unit tests, migration tests against a disposable Postgres, frontend typecheck + parser tests + build). | No | Low. |
| CI-2 | **7 of 135 backend tests fail on any clean checkout** (`test_player_tracking.py` needs a gitignored local video). Baseline run: 128 passed, 1 failed, 6 errors. | Data-dependent integration tests without a skip guard. | `backend/tests` | **Medium** | Skip with a clear reason when the clip is absent. | No | None. |
| CI-3 | **`npm run lint` is broken** (`eslint: command not found`; ESLint is not a dependency). The repo docs tell contributors to run it. | Script left over from the v0 template / `next lint` removal. | Frontend tooling | **Low** | Provide a working check (`typecheck`) and fix the docs; add ESLint later if the team wants lint rules. | No | None. |
| FE-1 | **The recordings list signs up to 100 video URLs per page load that no UI consumes.** No page reads `videoUrl` from `/api/recordings`. | Leftover from an earlier list design. | `/api/recordings`, Supabase Storage API | **Medium** | Stop signing in the list endpoint. | No | None. |
| FE-2 | **Schema-drift fallbacks in six routes** (retry loops that strip missing columns, follow-up writes for columns that "may not exist"). They hide DB-1 and complicate every route. | Compensation for DB-1. | `status`, `recordings`, `recordings/[id]`, `players`, `players/[id]`, `create-upload` routes | **Medium** | Remove after the baseline is applied; the schema check tool replaces them. | No (depends on DB-1) | Low with the documented deploy order. |
| OPS-1 | **Lifecycle jobs are manual.** The reaper, raw-video retention sweep, and storage cleanup are CLI scripts run by hand; production shows the consequence (13 rows in dead states). | No scheduler. | Supabase, `backend/tools` | **Medium** | Database maintenance function scheduled with `pg_cron` (no added infrastructure cost); Storage sweeps remain CLI tools. | Yes | Low. First run changes the 13 dead rows to `failed` (no data deleted). |
| DOC-1 | **Documentation cannot onboard a developer.** README has no setup, env, migration, test, or deploy instructions and advertises GPT-4o-mini; `.env.example` points to a `SETUP.md` that does not exist; `CLAUDE.md` lists routes that now redirect and an outdated schema; the frontend README is the v0 template with a private dashboard link; `SECURITY.md` embeds the Supabase project ref. | Docs not maintained with the code. | Docs | **Medium** | Rewrite README (15 sections), add `supabase/README.md`, correct `CLAUDE.md`, replace private URLs with placeholders. | No | None. |
| HYG-1 | An untracked `supabase_logs.csv` (project URL, user ids in request paths) sits at the repo root and is not ignored. | Local export. | Git hygiene | **Low** | Ignore `supabase_logs*.csv`. The file itself is the owner's and is left in place. | No | None. |

### Suspected (could not be observed in production)

| ID | Suspicion | Why it matters | How it is handled |
|---|---|---|---|
| S-1 | `matches.user_id` may have no foreign key to `auth.users`. | Deleting an account would then orphan recordings, or fail outright: account deletion cascades to `players`, and the `NO ACTION` `player_id` FK blocks it. | The integrity migration adds the FK (`ON DELETE CASCADE`, matching the team's 2026-09-10 decision for players) only if none exists and reports any existing definition. All current owners exist in `auth.users` (verified), so it validates. |
| S-2 | `matches` may carry a permissive authenticated policy (dashboard templates create `USING (true)` policies). With open signup, any account could then read all recordings — and with an INSERT/UPDATE policy, point `results_path` at another recording and have the API sign it. | Cross-tenant data and video exposure. | Canonicalized by DB-6 regardless of what exists today; prior policies are saved for rollback. |
| S-3 | `20260910_players_cascade_on_user_delete.sql` may not have been applied (its sibling from four days later was not). | Deleting an account would turn that coach's private roster into template rows visible to every user. | Re-asserted idempotently by the integrity migration. |
| S-4 | Production indexes are unknown; migrations create none for the `user_id` + `created_at` list query. | Negligible at 43 rows; grows with use. | `CREATE INDEX IF NOT EXISTS`. |
| S-5 | The Modal webhook holds the HTTP request for the entire run; correctness relies on Modal continuing after the Vercel probe disconnects. | Works in production today; a platform behavior change would stop all processing. | Recommendation only (spawn pattern); not changed in this sprint. |
| S-6 | During the upload phase, encode (≤15 min budget) and upload (≤10 min) run with no heartbeat. | Any heartbeat-based reaper with a shorter window would kill live runs. | Heartbeats are added before and after these phases; the stale window (20 min) exceeds the longest silent phase. |

## Areas reviewed without material findings

- Storage hygiene: no orphaned folders in `raw-videos` or `results`; every stored path is prefixed with its row id; no dangling `player_id` references; no duplicate players per owner; all owners exist in `auth.users`.
- Storage buckets: user-data buckets are private, with size and MIME limits as documented.
- Webhook auth (`hmac.compare_digest`), payload validation in `backend/app.py`, the image proxy's SSRF defenses, security headers/CSP in `next.config.mjs`, and per-route ownership filters.
- No committed secrets were found in tracked files (pattern scan for JWTs, OpenAI keys, Supabase access tokens).

## What was not changed, and why

- CV models and thresholds: no concrete defect was identified in this audit; the open accuracy items in `docs/2026-07-05-courtcheck-triage.md` (E2–E5) need product decisions or labeled data.
- Modal topology (S-5): a working production path; changing it needs a deploy to verify.
- Existing audit history: purging the telemetry rows already in `audit_log` is irreversible and needs the owner's approval; a function is provided instead.

## Resolution status (end of sprint, 2026-12-23)

"Fixed in repo" means implemented and tested on branch
`fix/2026-12-db-integrity-model-migration`. Nothing has been applied to the
production database or deployed yet; `supabase/README.md` has the runbook.

| ID | Status | Evidence | What remains |
|---|---|---|---|
| DB-1 | Fixed in repo | Baseline `20260401000000_baseline_matches.sql`; migrations renamed to unique ordered versions; `20261223000000_matches_integrity.sql` converges production (adds `camera_id`/`camera_match`, converts `notes` to `jsonb` losslessly); `python -m backend.tools.check_schema` lists exactly the expected gaps in production today. A fresh database and a replica of production's history converge to the same schema fingerprint. | Apply to production; then `check_schema` must report no drift. |
| DB-2 | Fixed in repo | Attempt columns and guarded RPCs in `20261223000001_processing_attempts.sql`; `trigger-process` claims atomically (8 concurrent claims → 1 winner in tests) and rate-limits starts, not rows; workers stop when superseded; the reaper judges staleness by the last heartbeat. | Storage keys are still per recording (`<id>/processed.mp4`): a run superseded *during* its upload can still overwrite the file. A heartbeat right before the upload narrows the window; per-attempt keys would close it. |
| DB-3 | Fixed in repo | `complete_match_processing` writes every result and `done` in one statement; retries recognize a lost response as success. | — |
| DB-4 | Fixed in repo | `player_id` FK `ON DELETE SET NULL`; transactional `delete_player` RPC (tested, including a delete racing a new upload). | — |
| DB-5 | Partly fixed | The audit trigger skips telemetry-only and no-op updates; scheduled maintenance prunes `rate_limit_events` to 24 h. | Existing audit noise (7,402 of 8,663 rows) stays until the owner runs `purge_audit_telemetry_noise(true)` (irreversible, needs approval). |
| DB-6 | Fixed in repo | Prior `matches` policies are backed up, replaced by owner-only `SELECT`; `anon` has no access, `authenticated` cannot write; `CHECK` that artifact paths are scoped to the row (all 43 production rows pass in rehearsal). | — |
| AI-1 | Fixed in repo | `backend/pipeline/scouting.py`: `gpt-6.1-terra` (effort `low`) via the Responses API with strict Structured Outputs, bounded timeout/retries, validation, env-overridable config. Chosen by a blind evaluation on production-derived data; see `docs/2026-12-23-scouting-model-evaluation.md`. | Deploy to Modal before 2027-01-14. |
| SEC-1 | Partly fixed | `next` 16.5.3; unused `zod`, `@hookform/resolvers`, `react-hook-form` removed; `npm audit fix`; weekly dep-scan schedule. No critical or high advisories remain. | 2 moderate advisories (`postcss-selector-parser` via `@tailwindcss/typography`); the only offered fix is a breaking downgrade. |
| CI-1 | Fixed in repo | `.github/workflows/ci.yml`: backend tests, migration tests against Postgres 17, frontend typecheck, tests, and build. | Not run yet: it runs on pull requests into `main` and on pushes to `main`, so the first run is the pull request that merges this work. |
| CI-2 | Fixed | The data-dependent tests skip with a reason when the clip is absent. | — |
| CI-3 | Fixed differently than proposed | ESLint 9 and `eslint-config-next` are installed with a flat config, so `npm run lint` runs. It reports 24 errors and 21 warnings, none on lines changed in this sprint; lint is therefore not a CI gate yet. | Fix the existing lint errors, then gate CI on lint. |
| FE-1 | Fixed | `/api/recordings` no longer signs video URLs. | — |
| FE-2 | Fixed in repo | Fallbacks removed from all six routes. | The new routes require the migrations: apply them **before** merging to `main` (Vercel deploys `main`). |
| OPS-1 | Fixed in repo | `run_courtcheck_maintenance()` scheduled every 15 minutes with `pg_cron` (warns if the extension is unavailable). | Storage sweeps remain manual CLI tools. |
| DOC-1 | Fixed | README rewritten; `supabase/README.md`, backend and frontend READMEs, `.env.example`, `CLAUDE.md`, `SECURITY.md` updated. | — |
| HYG-1 | Fixed | `supabase_logs*.csv` ignored; the file is untouched. | — |
| S-1–S-4 | Handled | FK, policies, players cascade, and index are asserted idempotently by the integrity migration. | — |
| S-5 | Not changed | — | Recommendation stands (spawn pattern). |
| S-6 | Fixed in repo | Heartbeats before encode and before upload; the longest silent phase (15-min encode budget) is under the 20-minute stale window, and the Modal function itself times out at 30 minutes. | — |

## Status update (2026-12-24)

The production-readiness sprint (`feature/courtcheck-production-readiness`)
changed these rows; the full account is
[`2026-12-24-production-readiness-sprint.md`](2026-12-24-production-readiness-sprint.md).

| ID | Now |
|---|---|
| DB-2 | Storage race closed: each run writes only to `results/<match id>/runs/<attempt id>/`, and `complete_match_processing` rejects paths outside the completing attempt's folder (`20261224000000_processing_run_storage.sql`). |
| DB-4, S-1–S-4 | The integrity migration no longer changes foreign keys; it reports them. Changing `matches.player_id` would change what deleting a coach account does, and that policy is undecided (`supabase/README.md`, "Account deletion"). Player deletion is unaffected: `delete_player` removes the player and their recordings in one transaction. |
| DB-5 | The owner decided to keep all audit rows, including the 7,402 progress-only rows; `purge_audit_telemetry_noise` was removed from the maintenance migration. |
| SEC-1 | Fixed: the unused `@tailwindcss/typography` (the source of both moderate advisories) was removed; `npm audit` reports 0 vulnerabilities. |
| CI-3 | Fixed: lint has 0 errors (4 warnings), and CI gates on ESLint, Ruff, and Conventional Commits. |
| S-5 | Implemented: the webhook answers 202 after queueing the GPU job (`process_video` spawns `process_recording`). |
| AI-1 | Verified live on the production OpenAI account, with `gpt-6-luna` as fallback. Production Modal still runs the old worker (`gpt-4o-mini`): deploy before 2027-01-14. |
| DB-1 | Migrations rehearsed on a copy of production; not applied yet (needs the project owner's `supabase login`). |
