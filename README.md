# CourtCheck <img src="https://github.com/AggieSportsAnalytics/CourtCheck/blob/cory/images/courtcheck_ball_logo.png" alt="CourtCheck Logo" style="width: 80px; vertical-align: middle;">

**AI-powered tennis analytics by [Aggie Sports Analytics](https://aggiesportsanalytics.com)** — *See every shot. Know every move.*

🎾 **[courtcheck-rho.vercel.app](https://courtcheck-rho.vercel.app)**

## 1. Project overview

Every game day, UC Davis tennis coaches face six singles matches of footage to
review. CourtCheck turns a single baseline video into tracked shots, bounces,
positioning heatmaps, rally breakdowns, and a short written scouting report, with
no sensors or special equipment: upload an MP4 and read the analysis minutes later.

## 2. Main features

- **Ball and bounce tracking** — frame-by-frame trajectory and bounce detection, in/out calls.
- **Player tracking and positioning** — both players tracked; court coverage and baseline-distance breakdowns.
- **Stroke and shot analysis** — forehand/backhand/serve classification from pose, an interactive shot map.
- **Rallies and coach insights** — rally lengths and outcomes, error patterns, net approaches.
- **AI scouting report** — six short sections a coach can read in two minutes, grounded only in the measured numbers.
- **Recordings library and rosters** — per-coach recordings, players, timed notes, favorites, reprocessing.

## 3. Architecture overview

```
Browser ──▶ Next.js on Vercel (UI + /api routes) ──▶ Supabase (Postgres, Auth, Storage)
              │  1. create-upload: row + signed upload URL       ▲
              │  2. browser PUTs the video to Storage            │ progress, results
              │  3. trigger-process: claim an attempt ──▶ Modal webhook (CPU) ──queues──▶ GPU job (A10G)
              ▼                                          CV pipeline → OpenAI → Storage
          polls /api/status until done
```

- **Frontend and API** (`frontend/web`): authenticates with the user's Supabase
  session and reads/writes the database with the service-role key, filtering
  every query by owner. No table is written from the browser.
- **Database** (`supabase/`): Postgres with RLS. Processing state changes are
  atomic database functions keyed by a per-run *attempt id*, so duplicate or
  stale runs cannot overwrite each other; a `pg_cron` job fails runs that stop
  responding and expires abandoned uploads. See [`supabase/README.md`](supabase/README.md).
- **Processing** (`backend/`): a small Modal web endpoint (`process_video` in
  `backend/app.py`) checks the webhook secret and the payload, queues the GPU
  job, and answers `202` within seconds. The GPU job (`process_recording`)
  downloads the video and runs `backend/pipeline/run.py`, which uploads the
  rendered video and heatmaps into the run's own Storage folder and writes all
  results in one database call.

## 4. Technology stack

| Area | Technology |
|---|---|
| Frontend | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS 4, Radix UI, SWR |
| Backend | Python 3.10 on Modal (A10G GPU), FastAPI endpoint |
| Computer vision | TrackNet (ball), InpaintNet (trajectory), YOLOv8m-pose (players), CatBoost (bounces), TCN (strokes), OpenCV homography |
| AI reports | OpenAI `gpt-6.1-terra` via the Responses API with Structured Outputs |
| Data | Supabase: Postgres, Auth (email + Google), Storage, `pg_cron` |
| Hosting / CI | Vercel, Modal, GitHub Actions (tests, migrations, CodeQL, dependency and secret scans) |

## 5. Repository structure

```
backend/
  app.py              Modal app: webhook (validates, queues) + GPU job; images, secrets
  pipeline/           run.py (orchestration), attempts.py (DB writes), scouting.py (AI report),
                      storage.py (uploads), rallies.py, config.py (all tunables + model choice)
  models/ vision/     model wrappers; homography, drawing, heatmaps, camera identification
  tools/              ops CLIs: check_schema, reap_stuck_processing, cleanup_*, calibrate_court, ...
  eval/               pipeline accuracy eval; eval/scouting/ (AI-report model comparison)
  training/           model training scripts
  tests/              pytest suite
frontend/web/         Next.js app (app/, components/, lib/, hooks/)
supabase/             migrations/, rollback/, tests/
docs/                 audits, evaluations, specs, brand
```

## 6. Local development setup

Prerequisites: Python 3.10–3.12, Node.js 22.18+ (24 recommended), PostgreSQL 15+
client/server binaries (for the database tests), ffmpeg, and access to a Supabase
project. Model weights are not in git (see section 9).

```bash
git clone https://github.com/AggieSportsAnalytics/CourtCheck.git && cd CourtCheck
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt pytest
cp .env.example backend/.env                     # fill in values (section 7)
cd frontend/web && npm install && cp ../../.env.example .env.local   # keep the frontend values
npm run dev                                      # http://localhost:3000
```

The upload flow needs a deployed Modal endpoint (`MODAL_FUNCTION_URL`); everything
else in the UI works against Supabase alone.

## 7. Environment variables

Placeholders only; see [`.env.example`](.env.example). Never commit real values.

| Variable | Used by | Where it lives in production |
|---|---|---|
| `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Browser + API routes | Vercel |
| `SUPABASE_SERVICE_ROLE_KEY` | API routes (server only) and Modal worker | Vercel; Modal secret `supabase-secrets` |
| `SUPABASE_URL` | Modal worker, backend tools | Modal secret `supabase-secrets` |
| `MODAL_FUNCTION_URL` | API route `trigger-process` | Vercel |
| `MODAL_WEBHOOK_SECRET` | API route and Modal webhook (bearer secret) | Vercel; Modal secret `webhook-secret` |
| `OPENAI_API_KEY` | Modal worker (scouting report) | Modal secret `openai-secrets` |
| `SCOUTING_REPORT_MODEL`, `SCOUTING_REPORT_REASONING_EFFORT` | Optional model override | Modal secret `openai-secrets` |
| `SCOUTING_REPORT_FALLBACK_MODEL`, `SCOUTING_REPORT_FALLBACK_REASONING_EFFORT` | Optional fallback-model override (empty model disables the fallback) | Modal secret `openai-secrets` |
| `DELETE_RAW_AFTER_PROCESS` | Optional: delete the raw upload after a successful run (`1`) | Modal |

The service-role key bypasses RLS: it must never appear in client code or in a
`NEXT_PUBLIC_*` variable.

## 8. Database setup and migrations

All schema lives in `supabase/migrations/` (ordered, idempotent). For a **new
project**, apply every file in order (SQL editor or `supabase db push`). For the
**existing production project**, follow the runbook in
[`supabase/README.md`](supabase/README.md): check the remote schema
(`python -m backend.tools.check_schema`), rehearse on a local copy
(`python supabase/tests/rehearse_on_production_copy.py`), back up, apply the
2026-12-23 migrations, verify, then deploy code (database → Vercel → Modal).
Rollback scripts are in `supabase/rollback/`.

## 9. Backend setup

```bash
pip install -r requirements.txt
python -m backend.pipeline.run --video clip.mp4 --output out.mp4   # local_mode: no database or Storage writes
```

Weights go in `backend/weights/` (not distributed in this repository; ask the
maintainers): `tracknet_v2_official.pt`, `inpaint_net_weights.pt`,
`keypoints_model.pth`, `bounce_detection_weights_ucd.cbm`, `stroke_classifier_tcn.pt`
(optional legacy `stroke_classifier_weights.pth`). `yolov8m-pose.pt` downloads
automatically. Tunables, including the AI model, are in `backend/pipeline/config.py`.
Camera calibration is described in [`backend/README.md`](backend/README.md).

Operations tools (dry run by default; `--apply` to act): `check_schema`,
`reap_stuck_processing`, `cleanup_old_raws` (7-day raw retention),
`cleanup_storage`, `purge_zombie_recordings` — all under `python -m backend.tools.<name>`.

## 10. Frontend setup

```bash
cd frontend/web
npm install
npm run dev        # development server
npm run typecheck  # TypeScript
npm test           # scouting-report parser tests (node --test)
npm run build      # production build
```

Pages: `/` dashboard, `/upload`, `/recordings`, `/recordings/[id]`, `/players`,
`/players/[id]`, `/profile`, `/settings`, `/onboarding`, `/landing`, `/auth/*`.
API routes are in `app/api/` (see [`frontend/web/README.md`](frontend/web/README.md)).

## 11. Computer vision pipeline

`run_pipeline` streams the video twice and never holds all frames in memory:

1. **Pass 1, tracking** — ball (TrackNet + far-court ROI pass, InpaintNet gap
   filling), players and pose (YOLOv8m-pose, filtered to the two players), court
   homography (calibration per identified camera, else keypoint detection).
2. **Events** — bounces (CatBoost on the raw trajectory), swings and strokes (pose
   TCN, mirrored for left-handed players), shots paired to bounces, rallies,
   coverage grid, position/net/error summaries.
3. **Pass 2, rendering** — ball trail, court lines, player boxes, stroke labels, minimap.
4. **Outputs** — heatmaps, AI scouting report, H.264 encode with the source
   audio, resumable upload to Storage, then one `complete_match_processing` call
   that writes every result and marks the recording done.

Progress is reported throughout; if the recording is reprocessed, deleted, or
the run is declared stale, the worker's next write is refused and it stops.

## 12. AI scouting report

`backend/pipeline/scouting.py` builds a data block from the measured statistics
(missing values shown as N/A; counts that contradict each other, such as stroke
counts far above the tracked shots, are left out and named instead), asks the
model for six sections through a strict
JSON schema, validates and cleans them, and stores them as numbered text that the
recording page renders. The model is set in one place
(`DEFAULT_SCOUTING_MODEL` in `backend/pipeline/config.py`, overridable with
`SCOUTING_REPORT_MODEL`). Requests time out after 40 s with SDK retries for rate
limits and server errors. If the primary model still gives no report (retired or
inaccessible model, rejected parameter, outage, invalid output after one re-ask),
the fallback model (`gpt-6-luna`, `SCOUTING_REPORT_FALLBACK_MODEL`) is asked once,
and the log names the model that wrote the report. A failed report never fails the
recording (the page shows "No report was generated"). Responses are not stored by
OpenAI (`store=false`).

The model was chosen by comparing candidates on production recordings and edge
cases ([`docs/2026-12-23-scouting-model-evaluation.md`](docs/2026-12-23-scouting-model-evaluation.md));
re-run that comparison (`backend/eval/scouting/README.md`) before changing models.

## 13. Testing

```bash
python -m pytest backend/tests -q                  # backend (data-dependent tests skip without local footage)
ruff check backend supabase                        # Python syntax errors and undefined names
supabase/tests/run_db_tests.sh                     # migrations, RLS, state machine, concurrency, rollback
cd frontend/web && npm run lint && npm run typecheck && npm test && npm run build
```

Optional: `POSTGREST_BIN=/path/to/postgrest python supabase/tests/postgrest_contract.py`
(API contract through a real PostgREST), `python supabase/tests/rehearse_on_production_copy.py`
(read-only production rehearsal), and the scouting-model evaluation. CI
(`.github/workflows/ci.yml`) runs all of the above except the optional checks
on pull requests into `main` and on pushes to `main`, and checks that every
pull-request commit follows Conventional Commits. How to contribute, and what
"done" means: [CONTRIBUTING.md](CONTRIBUTING.md).

## 14. Deployment

1. **Database** — apply new migrations first (section 8).
2. **Frontend** — Vercel builds `frontend/web` from `main`; set the variables in section 7.
3. **Backend** — `modal deploy backend/app.py` (secrets `supabase-secrets`,
   `openai-secrets`, `webhook-secret` must exist; weights must be in `backend/weights/`).
   Set the Vercel `MODAL_FUNCTION_URL` to the deployed endpoint. Deploy after
   the frontend: the webhook rejects requests without the attempt id that
   `/api/trigger-process` sends since 2026-12-23, while the new frontend still
   works with the previous webhook (it waits up to 25 s for an answer and then
   leaves the run to the worker).

## 15. Known limitations

- Recordings are limited to 15 minutes (client check) because a Modal run is capped at 30 minutes.
- Calibrated cameras: UC Davis courts 2, 4, and 6 are recognized automatically; other courts fall back to filename hints or per-video court detection.
- Shot-map seeking targets the bounce, not the stroke, and assumes constant frame rate (`docs/2026-07-05-courtcheck-triage.md`, E2).
- "Missed returns" can include opponent winners; unbound players are assumed right-handed (triage E3, E4).
- The bounce model was validated on Court 2 footage only (triage E5).
- Model weights are not public.

Built by Aggie Sports Analytics at UC Davis. 🐮
