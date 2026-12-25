# Production activation report — 2026-12-24

Activation of the production-readiness release
(`feature/courtcheck-production-readiness`, see
[the sprint report](2026-12-24-production-readiness-sprint.md)).

**Outcome: blocked before any production change.** The owner approved a new
Modal token at 15:45 PST and signed in the GitHub CLI at about 15:55 PST; the
release pull request (#94, draft) passes CI. Still waiting on the owner:
`supabase login` (the Supabase CLI refuses to start a login for an agent) and
revoking the exposed Modal tokens in the dashboard (no CLI or API for it). The
production database, `main`, Vercel production, and Modal production are
exactly as they were before this activation. Everything that does not need
those steps is done, and the remaining steps are listed in order at the end.

## Status

| Step | Status | Result |
|---|---|---|
| Inspect authentication | Completed | Git push credentials and the Vercel CLI (`amaj-4063`) work. GitHub CLI, Supabase CLI: not logged in. Modal: the exposed tokens are still the active ones. |
| Rotate the Modal token | **Partly done** | New `courtcheck` token created, verified, and active since 15:45 PST. The two exposed tokens still authenticate (checked 15:48 PST) until revoked in the dashboard. |
| Supabase CLI login | **Blocked** | Only the owner can run `supabase login`: started by an agent, the CLI answers "You can't log in for your human". |
| Production database migration | Not attempted | Needs the Supabase login. Production checked read-only (below). |
| Release checks | Completed | All pass, including CI replicated on Python 3.10 (one CI break found and fixed). |
| Push `feature/courtcheck-production-readiness` | Completed | Pushed without force. |
| Pull request | Completed (draft) | [#94](https://github.com/AggieSportsAnalytics/CourtCheck/pull/94) into `main`, opened as a draft so it cannot be merged before the migration. All 12 checks pass (CI, CodeQL, pip-audit, npm audit, TruffleHog, Vercel preview) after one test-harness fix. |
| Merge into `main` | Not attempted | Must wait for the migration: the new code calls database functions production does not have yet. |
| Vercel production deployment | Not attempted | Follows the merge. The release branch's preview build succeeded on Vercel. |
| Modal deployment | Not attempted | Needs the migration first. Production still runs the September worker (`gpt-4o-mini`). |
| Production smoke tests | Not attempted | Need both deployments. |
| Three-hour timeout validation | Not attempted in production | Needs the Modal deployment. |
| GPU cost estimate, stale copy list | Completed | Below. |

## 1. Credentials

- **Modal.** `~/.modal.toml` holds two profiles, and both tokens were in the
  file when it was printed during the sprint: `courtcheck` (`ak-b8zw…Rzn`,
  created 2026-09-12, workspace `courtcheck`) and `anikmajumdar`
  (`ak-AGCP…2gC`, created 2026-06-17, personal workspace). Modal creates tokens
  only in a browser (the `modal token new` approval page or the dashboard) and
  revokes them only in the dashboard; the CLI has no revoke command.
  - 12:5x PST: the first approval request (code 457-23J) went unanswered and
    was cancelled.
  - 15:45 PST: at the owner's request a new request (code V4F-MBQ) was sent and
    approved. The new token `ak-tOda…uII` is now the `courtcheck` profile's
    token; Modal verified it, and it can see the deployed `tennis-modal` app.
  - 15:48 PST: **the old `courtcheck` token still authenticates**, so it has
    not been revoked yet; `ak-AGCP…2gC` was not rotated either.

  No token value appeared in any output, commit, or report.
- **Supabase.** `supabase projects list`: "Access token not provided". The CLI
  refuses to log in on behalf of a person. No other route to the database was
  used (for example a password from Vercel's environment); the migration
  waits for the owner's login.
- **GitHub.** At first `gh` was not logged in (no keychain credential was
  extracted to work around that). At about 15:55 PST the owner approved a
  device sign-in that this session started: `gh` is logged in as
  `AnikMajumdar` (scopes `repo`, `read:org`, `gist`; permission `WRITE`). `main`
  has no branch protection and no required checks; the release still goes
  through a pull request and CI, as earlier releases did. The git credential
  helper (`osxkeychain`) was not changed.
- **Vercel.** CLI logged in as `amaj-4063`. Project `courtcheck`
  (`amaj-4063s-projects`), root `frontend/web`, production branch `main`,
  deploys from GitHub on every push.

## 2. Production database

**Migration status: not applied.** Production has none of the four pending
migrations (`claim_match_processing` answers 404).

**Read-only check of production on 2026-12-24, about 12:50 PST** (service-role
reads only), identical to the morning's baseline:

| | Count |
|---|---|
| Recordings (`matches`) | 43: 27 done, 10 pending, 3 processing, 3 failed |
| Audit rows (`audit_log`) | 8,663 (7,402 of them progress-only, counted in the morning) |
| Players | 190 |
| Accounts (`auth.users`) | 102 |

**The plan is unchanged from the rehearsal.** No file in
`supabase/migrations` or `supabase/rollback` changed after
`96c5d650` (10:20). The rehearsal on a copy of production passed after that,
on the final branch: all 43 recordings unchanged, account deletion identical
(36 accounts deleted, 3 blocked by `matches_player_id_fkey`), all 8,663 audit
rows kept through the migrations and a maintenance run, and rollback restores
the data. The sequence (`supabase/README.md`, "Applying migrations to
production"):

1. record the 20 legacy versions `20260401000000` … `20260914000000` as
   applied (`supabase migration repair`); `20260910000000` is recorded, never
   run, because running it could change account deletion;
2. dry run, which must list exactly `20261223000000_matches_integrity`,
   `20261223000001_processing_attempts`, `20261223000002_maintenance`, and
   `20261224000000_processing_run_storage`;
3. push those four (each one transaction; none deletes a row or changes a
   foreign key);
4. verify with the inspection query, `check_schema`, and the counts above.

**Expected after the migration** (rehearsed, not a defect): the scheduled
maintenance job's first run, within 15 minutes, marks the 3 recordings stuck in
`processing` since October and the 10 abandoned `pending` uploads as `failed`,
with a message telling the coach what to do. No row is deleted; each of those
status changes adds an audit row, so the audit count will grow above 8,663
while every existing row stays.

## 3. Git

| | |
|---|---|
| Release branch | `feature/courtcheck-production-readiness`, pushed to `origin` |
| Release head before this report | `9d33a074` |
| `main` (local and remote) | `0d67395afc4bf71fa34c4d3ce292cc807101aa1f`, unchanged; no merge, no push |
| Range over `main` | 65 non-merge commits before this report, all Conventional Commits; `main` is an ancestor (no conflicts possible) |
| Feature branches | the sprint's 13, plus `fix/modal-sdk-compat`, `fix/codeql-test-alerts` (below), and `docs/production-activation-report` (this report); all merged into the release branch with `--no-ff` |
| Established merge strategy | GitHub pull requests; multi-commit branches merged with a merge commit (`#82`, `#86`, `#89`) |

**Release checks (all on the release branch):**

| Check | Result |
|---|---|
| Backend tests, Python 3.12 (`.venv`, Modal SDK 1.5.0) | 242 passed, 7 skipped |
| Backend tests, Python 3.10 with a fresh `requirements.txt` install (as CI) | 242 passed, 7 skipped, after the fix below |
| `ruff check backend supabase` | Pass |
| Database tests, PostgREST contract | Pass |
| Frontend lint / typecheck / tests | 0 errors (4 warnings) / pass / 14 of 14 |
| Frontend production build with CI's placeholder environment | Pass |
| Vercel preview build of the release branch (real environment) | Ready in 38 s; previews require Vercel login |
| Conventional Commits over `main..HEAD` (CI's check) | Pass |
| gitleaks over the 65 commits in `main..HEAD` | No leaks |
| Committed env files, media, weights, logs, caches | None (`.env.example` holds placeholders only) |

**Fixes made during the release checks.**

- Replicating CI on Python 3.10 with a fresh install failed 11 tests:
  `requirements.txt` does not pin `modal`, a fresh install gets Modal SDK
  1.6.4, and 1.6 removed `Function.get_raw_f()`, which the webhook tests and
  `backend/tools/local_worker.py` used. `fix/modal-sdk-compat` (`09d43706`)
  switches them to the public `.local()`, which works in 1.5 and 1.6.
  Production code paths were not affected.
- CodeQL on #94 reported two alerts in test tooling. The PostgREST contract
  test wrote its fixed, test-only JWT secret to a temporary config file;
  `fix/codeql-test-alerts` (`f325b132`) passes the settings through the
  environment instead. The end-to-end script uploads a test file to a local
  stack's signed upload URL by design (it refuses hosted URLs); that alert
  (#40) was dismissed as "used in tests" with that explanation. No open
  code-scanning alerts remain on #94.

GitHub reports 22 Dependabot alerts on the current `main` (4 critical, 4 high,
14 moderate). The release replaces the dependencies behind most of them (for
example `next` 16.3.8 → 16.5.3); on the release branch `npm audit` reports 0
and `pip-audit` only the exceptions documented in `dep-scan.yml`. Re-check the
alerts after the merge.

## 4. Vercel

- **Production:** unchanged. Current deployment
  `courtcheck-aouz8gs37-amaj-4063s-projects.vercel.app` (2026-10-01), served at
  **https://courtcheck-rho.vercel.app**.
- **Release preview:** `courtcheck-153jn0qtl-amaj-4063s-projects.vercel.app`,
  Ready. Preview deployments use the production Supabase variables, and the
  new routes need the new database functions, so features that start
  processing will not work there until the migration; they are behind Vercel
  login.
- **Environment:** the five variables the app reads (`NEXT_PUBLIC_SUPABASE_URL`,
  `NEXT_PUBLIC_SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`,
  `MODAL_FUNCTION_URL`, `MODAL_WEBHOOK_SECRET`) are set for Production (names
  checked; values not read). The webhook keeps its URL (`process_video`), so
  `MODAL_FUNCTION_URL` needs no change.

## 5. Modal and AI models

- **Production now:** app `tennis-modal`, deployed in September, calling
  `gpt-4o-mini`. **OpenAI shuts that model down on 2027-01-14**; after that,
  new recordings get no scouting report until the new worker is deployed
  (processing itself still succeeds).
- **Release configuration:** `gpt-6.1-terra` (reasoning effort `low`) with
  `gpt-6-luna` asked once as fallback, set only in
  `backend/pipeline/config.py`; `openai-secrets` sets no model override. No
  active code path uses a GPT-4-series model. Verified live on the production
  OpenAI account during the sprint; the deployed worker can only be verified
  after `modal deploy`.
- **Secrets:** `supabase-secrets`, `openai-secrets`, and `webhook-secret` exist
  (names checked) and were used successfully by the sprint's A10G runs.
- **Timeout:** the release sets `GPU_JOB_TIMEOUT_SECONDS = 10800` (3 hours) on
  `process_recording`. Modal allows 1 second to 24 hours. Production
  validation is pending; see section 6.
- **Risk:** both images use Python 3.10, and Modal warns that client 1.7.0
  drops Python 3.10. Deploy with the current client (1.5.0 in `.venv`) or
  move the images to Python 3.11+ (with a test run) before upgrading.

## 6. Smoke tests and timeout validation: not attempted

Production smoke tests need the migrated database and both deployments.
Planned once they exist, using a dedicated test coach account created for this
purpose (no existing coach data touched):

1. sign in on https://courtcheck-rho.vercel.app; upload a 15-second clip; check
   the processing run, the Modal job, results under
   `results/<id>/runs/<attempt>/`, a report from `gpt-6.1-terra`, and the
   recording page;
2. upload a non-video through the API; expect `failed` with "This file could
   not be read as a video…";
3. reprocess the clip; expect a new run folder and the previous run's files
   deleted;
4. **timeout:** upload an 8-minute recording. At the measured 4.6 s of A10G
   time per second of 30 fps video it needs about 37 minutes, which the old
   30-minute limit could not finish; completion proves the new limit is
   active. Cost about $0.70.

Evidence so far: the A10G runs on 2026-12-24 (15 seconds of video in 83.5 s; 2
minutes in 567 s), the code (`backend/app.py`), and Modal's documented limits.

## 7. Estimated A10G cost per 15-minute recording

Inputs: measured on the A10G with the production image, 2026-12-24 (about
0.154 s of job time per frame, plus about 15 s fixed); Modal's list prices on
the same day (A10 GPU $0.000275/s, CPU $0.0000131 per core-second, memory
$0.00000222 per GiB-second); assumed 2 CPU cores and 8 GiB in use (not
measured).

| 15-minute recording | Job time | GPU | CPU + memory | Total per run |
|---|---|---|---|---|
| 30 fps (27,000 frames) | about 70 min | $1.15 | about $0.18 | **about $1.35** |
| 60 fps (54,000 frames) | about 2 h 19 min | $2.29 | about $0.37 | **about $2.65** |

- **Retries:** the Modal function has no automatic retries, so each run is one
  job. A coach's Reprocess is a full extra run; at one reprocess per ten
  recordings, budget about $1.50 (30 fps) or $2.90 (60 fps) per recording.
- **Failed jobs:** an unreadable upload now fails before any model loads
  (about $0.01). A run that crashes costs the time used until then. A hung job
  holds the GPU until the 3-hour timeout: worst case about $3.20.
- **Before the release:** every recording over about 6 minutes (30 fps) ran
  into the 30-minute limit, so each attempt cost about $0.55 and produced
  nothing.
- **Not included:** Modal plan credits, OpenAI (about $0.002 per report),
  Supabase Storage and egress.

## 8. Remaining limitations and decisions

- **Stroke counts:** on 38 hand-labelled near-player contacts, the pipeline
  counts 49 strokes, of which 35 are real (precision 71%, recall 92%).
  Far-player strokes are not classified. Treat counts as approximate.
- **Court-position analytics** (bounces in/out, shot map, positions, errors)
  are wrong whenever the court is misplaced. Camera identification matched
  none of the recordings examined; the newer UC Davis camera angle has no
  calibration, and both fallbacks misplace its court.
- **Recording limits and pricing:** unchanged (15-minute cap). Whether about
  $1.35–2.65 per 15-minute recording is acceptable, or the cap should be
  lower, is the owner's decision.
- **Processing-time promises still saying 15 minutes** (not edited: the
  landing page is a locked design file, and the mocks are design history):
  - `frontend/web/public/landing.html` (live): lines 1141, 1194 ("Ready in
    about 15 minutes"), 1195, 1218, 1239;
  - `docs/brand-drop/mocks/landing.html`: lines 1226 ("under fifteen
    minutes"), 1280, 1304;
  - `docs/brand-drop/mocks/dashboard-empty.html`: lines 849, 925.

  The app's own pages say "about 5 to 10 minutes per minute of video".
- **Account deletion policy:** still undecided; unchanged by the release.
- **Modal tokens:** both exposed tokens remain valid until revoked; the
  deployment itself will use the new token.

## 9. What is needed, in order

1. **Owner, about 5 minutes:**
   - Modal dashboard → `courtcheck` workspace → Settings → API Tokens: revoke
     `ak-b8zw…Rzn` (created 2026-09-12). Keep `ak-tOda…uII` (created
     2026-12-24 15:45), the new one. In `anikmajumdar`, revoke `ak-AGCP…2gC`
     and, if that profile is still used, run
     `.venv/bin/modal token new --profile anikmajumdar`.
   - In a terminal in the repository: `supabase login`.
2. **Then the agent (or the owner) continues, in this order:**
   1. Migrate: the commands in `supabase/README.md`, "Applying migrations to
      production" (`supabase link`, snapshot, `migration repair` of the 20
      legacy versions, `db push --dry-run` showing exactly the four files,
      `db push --remote --skip-vault`, verification).
   2. Merge: mark #94 ready (`gh pr ready 94`), confirm CI is still green,
      then `gh pr merge 94 --merge`. Vercel deploys `main`; confirm that the
      deployment for the merge commit is Ready.
   3. Deploy the worker from `main`: `modal deploy backend/app.py`.
   4. Run the smoke tests and the timeout check in section 6.
3. **Deadline:** steps 1–2.3 before **2027-01-14**, when production loses its
   scouting model.
