# Production activation report — 2026-12-24

Activation of the production-readiness release (pull request
[#94](https://github.com/AggieSportsAnalytics/CourtCheck/pull/94); details of
the release in [the sprint report](2026-12-24-production-readiness-sprint.md)).
All times are PST.

**Outcome: CourtCheck is live on the release.** The production database was
migrated and verified (16:30), the release was merged into `main` (16:35),
Vercel production redeployed from it, and the Modal worker was redeployed
(16:38). The production smoke tests pass, the scouting reports come from
`gpt-6.1-terra`, and the three-hour timeout is confirmed (a 34-minute job ran
to its last stage). One blocker predates the release and needs the owner's
decision: **Supabase rejects any upload over 50 MiB, including the worker's
processed videos**, so recordings longer than about 2–2½ minutes cannot
complete (section 7). The two exposed Modal tokens still have to be revoked in
the dashboard.

## Status

| Step | Status | Result |
|---|---|---|
| Modal token rotation | **Partly done** | New `courtcheck` token since 15:45. The exposed tokens `ak-b8zw…Rzn` and `ak-AGCP…2gC` still work until the owner revokes them (Modal has no CLI or API for that). |
| Supabase CLI login | Completed | By the owner, 16:17. (The CLI refuses logins started by an agent.) |
| GitHub CLI login | Completed | By the owner (device sign-in), about 15:55. |
| Production database migration | **Completed and verified** | 4 migrations, 16:30:22–16:30:34, after the owner approved two deviations from the rehearsed plan (section 2). |
| Release checks and CI | Completed | All 12 checks on #94 pass. |
| Merge into `main` | Completed | #94 merged with a merge commit at 16:35:38: `main` = `953f596f`. |
| Vercel production | Completed | Deployment from `953f596f`, Ready, at https://courtcheck-rho.vercel.app. |
| Modal production | Completed | `tennis-modal` v136 from `953f596`, 16:38. |
| Production smoke tests | Completed | All functional checks pass; the long-recording checks hit the upload limit (section 6). |
| Three-hour timeout | **Validated** | An 8-minute recording's GPU job ran 34 minutes (past the old 30-minute limit) to its last stage. It then failed to save its result: the processed video exceeded the 50 MiB upload limit (section 7). |
| Scheduled maintenance | Completed | Runs every 15 minutes; the 16:45 and 17:00 runs failed the 13 stuck recordings, as rehearsed. |
| Uploads and results over 50 MiB | **Blocked (pre-existing)** | The Supabase project's upload limit rejects raw uploads over 50 MiB and processed videos over 50 MiB; recordings longer than about 2–2½ minutes cannot complete (section 7). |

## 1. Credentials

- **Modal.** `~/.modal.toml` held two profiles whose tokens were printed during
  the sprint: `courtcheck` (`ak-b8zw…Rzn`, created 2026-09-12) and
  `anikmajumdar` (`ak-AGCP…2gC`, created 2026-06-17). At 15:45 the owner
  approved a new `courtcheck` token (`ak-tOda…uII`), which Modal verified and
  which deployed v136. At 15:48 the old `courtcheck` token still authenticated.
  Revocation happens only in the Modal dashboard, and Computer Use (to click
  through it) cannot be enabled in an unattended session. No token value
  appeared in any output, commit, or report.
- **Supabase.** The owner ran `supabase login` (16:17); the CLI is linked to
  project CourtCheck. Production changes required the CLI's `--yes` consent
  flag, used only for the operations the owner approved.
- **GitHub.** `gh` is logged in as `AnikMajumdar` (write access). `main` has no
  branch protection; the release still went through a pull request and CI.
- **Vercel.** The CLI (`amaj-4063`) was used read-only. The project deploys
  `main` from GitHub; no Vercel setting was changed.

## 2. Production database

### Before applying: two deviations from the rehearsed plan

The read-only snapshot (`supabase/ops/inspect_production.sql`) showed three
things the rehearsal had not modeled:

1. **Migration history existed.** 4 entries recorded through the dashboard by
   kennyle9001 on 2026-05-21 (`20260521015308`, `20260521082505`,
   `20260521094403`, `20260521095312`). Their SQL is the same as the
   repository's `20260520000000` and `20260521000000`–`02` (the repository's
   `rls_hardening` only adds an existence check). The CLI refuses to push while
   the remote history has versions it cannot find locally.
2. **`pg_cron` was not installed** (available, version 1.6.4).
3. **A foreign key no repository migration creates:** `matches.user_id →
   auth.users` (`runs_user_id_fkey`, no `ON DELETE` rule). Deleting a coach who
   owns recordings therefore fails today; the documentation had assumed the
   recordings would be orphaned.

A rehearsal on a copy of production with production's real foreign keys
passed: all 43 recordings unchanged, all 8,663 audit rows kept, account
deletion identical before and after (26 of 39 probe accounts blocked by
`runs_user_id_fkey`, 13 deleted), rollback clean. The pending migrations
contain no `DROP`, `RENAME`, `TRUNCATE`, or data `DELETE`, and leave foreign
keys unchanged. **The owner approved** (16:26) marking the 4 dashboard entries
reverted and enabling pg_cron.

### What was run

| Time | Operation | Result |
|---|---|---|
| 16:27:51 | Data fingerprints (read-only) | 43 recordings, 8,663 audit rows (7,402 progress-only), 190 players, 102 accounts, 16 + 108 Storage objects |
| 16:28:15 | `migration repair --status reverted` (the 4 dashboard versions) | History rows removed; no SQL run; their full contents saved before |
| 16:28:22 | `migration repair --status applied` (the 20 repository versions) | Recorded; none run |
| 16:28:28 | `db push --dry-run` | Exactly the 4 pending migrations; no seeds or roles |
| 16:30:17 | Fingerprints again | Identical |
| 16:30:22–16:30:34 | `db push --remote --skip-vault` | `20261223000000_matches_integrity`, `20261223000001_processing_attempts`, `20261223000002_maintenance` (which installed pg_cron and scheduled the job), `20261224000000_processing_run_storage` |

### Verification

- **Data unchanged by the migration** (16:30:40, before the first scheduled
  run): every fingerprint identical — all 43 recordings (their original
  columns; `notes` compared as JSON), all 8,663 audit rows byte for byte, all
  players, accounts, and Storage objects.
- **Schema:** `supabase migration list` shows 24 versions applied, none only
  local or only remote; `python -m backend.tools.check_schema`: "Schema matches
  what the code expects." The inspection diff shows only the intended changes:
  pg_cron and the `courtcheck-maintenance` job (every 15 minutes), the new
  columns and checks, `notes` as `jsonb`, owner-only read access on `matches`
  in place of the three permissive policies, and the new functions (service
  role only; `complete_match_processing` enforces per-run paths).
- **Foreign keys identical before and after**, so account deletion is
  unchanged.
- **RLS from outside:** anonymous requests get 401 on recordings and 0 rows on
  players and audit rows; the new functions are not reachable anonymously.
- **Scheduled maintenance:** the 16:45 run expired the 10 uploads abandoned
  since October/November ("The upload did not finish. Upload the recording
  again."); the 17:00 run failed the 3 recordings stuck in processing
  ("Processing stopped responding. Press Reprocess to try again."). The audit
  log shows exactly 13 updates to original recordings since the migration,
  changing only `status`, `error`, `progress`, `processing_finished_at`, and
  `updated_at`. All 43 recordings remain: 27 done, 16 failed.
- **Audit rows:** the original 8,663 are byte-identical after the migration,
  both maintenance runs, and the smoke tests; new rows are only added (8,693 at
  17:01).
- **Existing coach accounts:** untouched (the `auth` schema is not changed by
  any migration; 102 accounts before, plus the test account).

## 3. Git and release

| | |
|---|---|
| Release branch | `feature/courtcheck-production-readiness` (pushed, never forced) |
| Pull request | [#94](https://github.com/AggieSportsAnalytics/CourtCheck/pull/94), 12 of 12 checks green, merged with a merge commit |
| `main` | **`953f596f`** (merge of `0d67395a` and `be7815b7`), the commit Vercel and Modal deployed |
| Feature branches | the sprint's 13, plus `fix/modal-sdk-compat`, `fix/codeql-test-alerts`, `docs/production-activation-report`, `docs/production-schema-facts`, `fix/e2e-report-heading`, `docs/production-activation-results`; all merged into the release branch with `--no-ff` and kept |

Fixes made during the release: Modal SDK 1.6 dropped `Function.get_raw_f()`,
which broke the webhook tests in CI (`09d43706`); CodeQL flagged the contract
test writing its test-only JWT secret to a file (`f325b132`; the end-to-end
alert was dismissed as "used in tests"); the local end-to-end check looked for
"Match Snapshot" while the page shows "Snapshot" (`9dc94a0a`, caught by the
production smoke test). This report and those last fixes reach `main` in a
follow-up pull request.

## 4. Vercel

Deployment `courtcheck-n7l6fmcn2-amaj-4063s-projects.vercel.app`, created
16:35:47, Ready, aliased to **https://courtcheck-rho.vercel.app**; GitHub
records it as the Production deployment of `953f596f`. Live checks: the sign-in
page loads, signed-out visitors go to the landing page, protected APIs answer
401. The five environment variables the app reads are set for Production; the
webhook URL did not change.

## 5. Modal and AI models

- `tennis-modal` **v136**, deployed 16:38 by `amaj` with client 1.5.0 from
  `953f596` (v135 was the September build from a working tree with uncommitted
  changes). Webhook: `https://courtcheck--tennis-modal-process-video.modal.run`;
  an unauthenticated POST gets 401.
- **Models:** the production log of the smoke run shows `[SCOUTING]
  model=gpt-6.1-terra effort=low ok=True served_by=gpt-6.1-terra attempts=1
  latency=6.6s` and "Report written by gpt-6.1-terra". `gpt-6-luna` is the
  configured fallback (not needed in these runs). No production path calls a
  GPT-4-series model, so the 2027-01-14 shutdown of `gpt-4o-mini` no longer
  matters.
- **Secrets:** `supabase-secrets`, `openai-secrets`, `webhook-secret` in use
  (names only checked; values never read).
- **Timeout:** `process_recording` is deployed with
  `GPU_JOB_TIMEOUT_SECONDS = 10800` (3 hours); section 6.

## 6. Production smoke tests

Dedicated test account `courtcheck-smoke-test@example.com`; clips cut from the
team's own footage of the new camera angle (`newFootage/`, not in git). No
existing coach data was used or changed.

| Check | Result |
|---|---|
| Coach signs in and reaches the dashboard (after onboarding) | Pass |
| Upload → processing run → Modal job → results | Pass: 61 s from upload to done; GPU job 53 s; files only in `results/<id>/runs/<attempt>/` |
| Scouting report by `gpt-6.1-terra` saved | Pass (800 characters; production log above) |
| Recording page: video, statistics, report | Pass: video served (HTTP 206); "Snapshot" section shows the report's text |
| Invalid upload (not a video, sent through the API) | Pass: failed before any model loaded, with "This file could not be read as a video. Upload the original recording (MP4 or MOV) and try again."; no result files |
| Reprocess | Pass: new attempt, results in a new run folder, the previous run's files deleted |
| Browser console | No unexpected errors |
| Upload of an 8-minute, 125 MB recording | **Rejected by Supabase: 413 "The object exceeded the maximum allowed size"** (section 7) |
| **Three-hour timeout:** 8-minute recording (42 MiB, 720p) named "Court2 …" (the slower calibrated path) | **Timeout validated; run failed at saving.** The job ran 16:56:04–17:30:13 (34 min) and reached "Saving your recording": under the old limit it would have been killed at 17:26. Storage then rejected the processed video (413 Payload Too Large on the resumable upload); the run deleted its partial results folder and failed with "The analyzed video could not be saved. Press Reprocess to try again." |

## 7. Blocker: uploads and results over 50 MiB are rejected

The `raw-videos` bucket allows 2 GiB and `results` 500 MiB, but the Supabase
project's global upload limit is lower: a 49 MiB test object was accepted and a
51 MiB one rejected with 413 (both probe objects deleted). That is Supabase's
default limit, and on the Free plan it cannot be raised. It applies twice:

- **Raw uploads:** an 8-minute, 125 MB recording was rejected in the browser
  ("Upload failed (400) … 413 Payload too large"). The app accepts 15-minute
  recordings but does not check the size first, so the coach learns this only
  after uploading.
- **Processed videos:** the worker's upload of the annotated video is rejected
  the same way. The 8-minute test recording uploaded fine at 42 MiB, ran its
  full 34-minute GPU job, and then failed at the last step. At the observed
  ~3 Mbit/s of processed video, anything longer than about 2–2½ minutes fails
  like this, after the GPU time is spent. The message tells the coach to press
  Reprocess, which cannot help until the limit changes.

Every production recording so far is 63 seconds or shorter, which is
consistent with this. Options (owner's decision; plan and costs are outside
this release's scope):

- raise the limit in Dashboard → Storage → Settings (on the Pro plan it can go
  far above the buckets' limits), which fixes both;
- or keep it, and make the app reject long or large recordings before upload
  (`frontend/web/hooks/useVideoUpload.ts`) with an honest limit of about
  2 minutes.

Related: the `results` bucket allows 500 MiB per object; at 60 fps a processed
15-minute recording could approach that once the global limit is raised.

## 8. Estimated A10G cost per 15-minute recording

Measured on the A10G with the production image on 2026-12-24. Speed depends on
the path a recording takes: a filename with a court number ("Court2 …") loads
that court's calibration and runs extra far-court passes; otherwise the court is
detected per recording. Prices: Modal list prices that day (A10
$0.000275/s; CPU and memory added for an assumed 2 cores and 8 GiB, about
$0.000044/s).

| 15-minute recording | Job time | Cost per run |
|---|---|---|
| No court name, 30 fps (2-minute benchmark: 250 s) | about 30 min | **about $0.57** |
| No court name, 60 fps | about 59 min | about $1.13 |
| Court name, 30 fps (2-minute benchmark: 567 s) | about 70 min | **about $1.33** |
| Court name, 60 fps | about 2 h 19 min | about $2.66 |

- No automatic retries are configured, so each run is one job; each Reprocess
  is a full extra run. At one reprocess in ten recordings, add 10%.
- Failed jobs: an unreadable upload fails before any model loads (about
  $0.01); a crash costs the time used; a hung job holds the GPU until the
  3-hour timeout (at most about $3.45).
- While uploads are capped at 50 MiB, recordings longer than about 2–2½
  minutes use their full GPU time and then fail to save (the 8-minute test:
  34 minutes, about $0.65 wasted); shorter ones cost under about $0.20.
- Not included: Modal plan credits, OpenAI (about $0.002 per report), Supabase
  Storage and egress.

## 9. Remaining limitations, risks, and decisions

- **Upload limit** (section 7): blocks real-length recordings.
- **Modal tokens:** revoke the two exposed tokens (section 10).
- **Stroke counts** are approximate: on 38 hand-labelled near-player contacts,
  49 strokes counted, 35 real (precision 71%, recall 92%). Far-player strokes
  are not classified.
- **Court-position analytics** (bounces in/out, shot map, positions, errors)
  are wrong whenever the court is misplaced. Camera identification matched
  none of the recordings examined; the newer UC Davis camera angle has no
  calibration, and both fallbacks misplace its court. A "Court2" filename on
  that footage loads a calibration that does not fit it.
- **Account deletion** is unchanged and still undecided: today, deleting a
  coach who owns recordings fails (`runs_user_id_fkey`). Databases built from
  the repository lack that key; production has it
  (`supabase/README.md`, "Account deletion").
- **Older recordings** keep their stored numbers until reprocessed.
- **Processing-time copy:** the app's pages say "about 5 to 10 minutes per
  minute of video" (the measured range is about 2–5 at 30 fps, double at 60
  fps). Still promising 15 minutes, not edited (locked design files):
  `frontend/web/public/landing.html` lines 1141, 1194, 1195, 1218, 1239;
  `docs/brand-drop/mocks/landing.html` lines 1226, 1280, 1304;
  `docs/brand-drop/mocks/dashboard-empty.html` lines 849, 925.
- **Modal client:** both images use Python 3.10, which Modal client 1.7 will
  not support; deploy with 1.5/1.6 until the images move to 3.11+.
- **Dependabot** reported 22 alerts on the old `main`; re-check them now that
  the release replaced most of those dependencies.
- **Test data left in production** (test account `0e7e0993`,
  `courtcheck-smoke-test@example.com`, no players): recordings `70aa22c2`
  (done), `b2c4fa07` and `0b06d0af` (failed, invalid uploads), `14461052` and
  `1b171a45` (empty, from the rejected 125 MB uploads; the maintenance job
  expires them after 24 hours), and `c8ad9b96` (the timeout run; failed at
  saving, see section 6). They can be deleted from that account's Recordings
  page; deleting the account itself fails while it owns recordings.

## 10. What is left

1. **Owner:** Modal dashboard → `courtcheck` workspace → Settings → API Tokens
   → revoke `ak-b8zw…Rzn` (keep `ak-tOda…uII`); in `anikmajumdar`, revoke
   `ak-AGCP…2gC` and run `.venv/bin/modal token new --profile anikmajumdar` if
   that profile is still used.
2. **Owner decision:** the upload limit (section 7).
3. **Owner decisions, not urgent:** account-deletion policy; calibrating the
   new camera angle; reprocessing older recordings; the landing-page copy;
   whether to remove the test data.
4. Merge the follow-up pull request with this report and the end-to-end check
   fix (docs and test only).
