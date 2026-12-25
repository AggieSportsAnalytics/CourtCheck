# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Engineering Standards

[CONTRIBUTING.md](CONTRIBUTING.md) is the source of truth for how changes are made here: branch naming, Conventional Commits (`<type>(<scope>): <description>`), code review, the Definition of Done, and the rules for testing, types, error handling, security, database migrations, APIs, and documentation. Follow it; this file only adds architecture and commands. Never commit to `main`, push, deploy, or write production data unless explicitly asked.

## Always-Active Skills

These skills must be followed at all times, without exception:

- **`verification-before-completion`** — Never claim work is done, fixed, or passing without running verification commands first. Evidence before assertions, always.
- **`test-driven-development`** — Write the test before the implementation for any new feature or bug fix.
- **`systematic-debugging`** — Always find the root cause before proposing a fix. No patches without investigation first.

## Project Overview

CourtCheck is a tennis video analysis application that uses computer vision and machine learning to analyze tennis match recordings. The system detects balls, court boundaries, bounces, and strokes, then overlays tracking data and a minimap on the processed video.

## Architecture

This is a full-stack monorepo with two main components:

### Backend (`/backend`)
- **Language**: Python 3.10
- **Deployment**: Modal serverless platform with GPU (A10G)
- **Entry Point**: `backend/app.py` - Modal app with two functions: the `process_video` web endpoint (CPU; checks the webhook secret and payload, queues the job, answers 202) and the `process_recording` GPU job (downloads the video from Supabase, runs the pipeline as the claimed attempt)
- **Core Pipeline**: `backend/pipeline/run.py` - Two-pass video processing (tracking, then drawing)
- **Dependencies**: PyTorch, Ultralytics (YOLO), OpenCV, CatBoost, FastAPI

**Key Modules**:
- `backend/models/` - ML model wrappers:
  - `ball_tracker.py` - YOLO-based ball detection (TrackNet)
  - `court_line_detector.py` - Court keypoint detection network
  - `bounce_detector.py` - CatBoost-based bounce detection
  - `stroke_detector.py` - Stroke/action recognition
  - `player_tracker.py` - YOLOv8m-pose player detection, tracking, and keypoints with player filtering
- `backend/vision/` - Computer vision utilities:
  - `homography.py` - Court perspective transformation
  - `court_reference.py` - Reference court diagram generation
  - `drawing.py` - Overlay rendering (ball traces, court lines, minimap)
  - `heatmaps.py` - Heatmap generation (bounce + player position heatmaps using histogram2d + gaussian blur)
  - `postprocess.py` - Post-processing utilities
- `backend/pipeline/` - Pipeline orchestration:
  - `run.py` - Main pipeline execution
  - `attempts.py` - All database writes for one processing attempt (guarded by the attempt id)
  - `artifacts.py` - Per-run Storage layout (`results/<match id>/runs/<attempt id>/`) and clean-up of replaced files
  - `publish.py` - Uploads a run's files into its own folder, then completes the recording in one guarded call
  - `scouting.py` - AI scouting report (Responses API, Structured Outputs)
  - `storage.py` - Supabase integration, video upload/download, ffmpeg streamable conversion
  - `config.py` - Configuration, including the only place the scouting-report model is named

**Model Weights**: Stored in `backend/weights/` (not checked into git). Required files:
- `tracknet_v2_official.pt` - Ball detection (TrackNet)
- `inpaint_net_weights.pt` - Ball trajectory gap filling (InpaintNet)
- `keypoints_model.pth` - Court keypoint detection model
- `bounce_detection_weights_ucd.cbm` - CatBoost bounce model (UC Davis retrain)
- `stroke_classifier_tcn.pt` - Pose-based stroke classifier (`stroke_classifier_weights.pth` is the optional legacy fallback)
- `yolov8m-pose.pt` - Player detection + pose (auto-downloads on first run)

### Frontend (`/frontend/web`)
- **Framework**: Next.js 16 (React 19) with TypeScript
- **UI**: shadcn/ui components with Tailwind CSS
- **Routing**: App Router (Next.js 13+ pattern)
- **Data fetching**: SWR hooks in `lib/hooks/useApiData.ts` calling the app's own `/api` routes
- **Data access**: API routes authenticate with the user's session, then use the service-role client (`lib/supabase/server.ts`) with an explicit owner filter; the browser client is used for auth only

**Page Routes**:
- `/` - Dashboard (main page)
- `/upload` - Video upload interface
- `/recordings` - View processed recordings list
- `/recordings/[id]` - Watch processed video with heatmaps, shot map, rallies, scouting report
- `/players`, `/players/[id]` - Roster and player profiles
- `/profile`, `/settings`, `/onboarding` - Account pages
- `/api/create-upload`, `/api/trigger-process`, `/api/status` - Upload and processing (trigger-process claims a processing attempt atomically)
- `/api/recordings`, `/api/recordings/[id]` - Recordings list and detail (detail signs video + heatmap URLs)
- `/api/players`, `/api/players/[id]` - Roster CRUD (player delete runs the `delete_player` database function)
- (`/match-stats`, `/overall-stats`, `/opponents` redirect to `/`)

## Development Commands

### Backend

**Install dependencies**:
```bash
cd backend
pip install -r ../requirements.txt
```

**Run pipeline locally** (for testing, requires weights):
```bash
# From project root
python -m backend.pipeline.run --video /path/to/video.mp4 --output output.mp4

# Note: This runs in local_mode (skips Supabase upload)
```

**Deploy to Modal**:
```bash
modal deploy backend/app.py
```

**Test Modal function locally** (runs the local entrypoint in local_mode on this machine):
```bash
modal run backend/app.py --video /path/to/video.mp4
```

**Check a deploy candidate on a Modal A10G** (production image, no deploy, no database writes):
```bash
modal run backend/tools/gpu_smoke.py --video /path/to/clip.mp4
```

**Run the whole app locally** (`supabase start`, `python -m backend.tools.local_worker`, Next.js against
the local stack; the worker refuses hosted projects): see README "Local development setup" and
`frontend/web/scripts/e2e/README.md` (end-to-end suite).

**Tests**:
```bash
python -m pytest backend/tests -q
ruff check backend supabase      # syntax errors and undefined names (ruff.toml); CI gates on it
supabase/tests/run_db_tests.sh   # migrations, RLS, attempt state machine, concurrency, rollback
```

**Environment variables** (create `backend/.env`; see `.env.example`):
- `SUPABASE_URL` - Supabase project URL
- `SUPABASE_SERVICE_ROLE_KEY` - Supabase service role key
- `OPENAI_API_KEY` - scouting report (production value lives in the Modal secret `openai-secrets`)

### Frontend

**Install dependencies**:
```bash
cd frontend/web
npm install
```

**Development server** (runs on http://localhost:3000):
```bash
cd frontend/web
npm run dev
```

**Production build**:
```bash
cd frontend/web
npm run build
npm start
```

**Checks**:
```bash
cd frontend/web
npm run typecheck   # tsc --noEmit
npm test            # node --test (lib/**/*.test.mjs)
npm run lint        # ESLint (0 errors; CI gates on it)
```

**Environment variables** (create `frontend/web/.env.local`):
- `NEXT_PUBLIC_SUPABASE_URL` - Supabase project URL
- `NEXT_PUBLIC_SUPABASE_ANON_KEY` - Supabase anonymous key
- `SUPABASE_SERVICE_ROLE_KEY` - server-only, used by API routes
- `MODAL_FUNCTION_URL`, `MODAL_WEBHOOK_SECRET` - processing webhook

## Video Processing Pipeline

The pipeline processes tennis videos in two passes using a **streaming approach** (never loads all frames into memory):

1. **Pass 1: Ball + Player Tracking** (frames 0-N)
   - Ball detection on every frame using TrackNet (+ far-court ROI pass, InpaintNet gap filling)
   - Player detection, tracking, and pose using YOLOv8m-pose
   - Results stored in `ball_track` list and `player_detections` list
   - Only detection results stored (not frame pixels) - memory efficient!
   - Player filtering: Keeps only 2 main players closest to court
   - Bounce detection using CatBoost on ball trajectory
   - Progress: 5% → 50%

2. **Pass 2: Drawing** (frames 0-N)
   - Court detection every 5th frame (court_detection_interval)
   - Homography estimation for perspective transform
   - Draw overlays: ball trace, court keypoints/lines, player bboxes, minimap
   - Minimap shows bird's-eye view of court with ball position and bounces
   - Homography matrices collected per-frame for heatmap generation
   - Progress: 50% → 95%

3. **Heatmap Generation** (post Pass 2, ~<1s overhead):
   - Uses homography matrices from Pass 2 to project positions to court-space
   - Rally filtering via `detect_shot_frames()` — only counts frames during active play
   - **Bounce heatmap**: Direct circle drawing on court reference for each detected bounce
   - **Player position heatmap**: `np.histogram2d` binning + `scipy.ndimage.gaussian_filter` for smooth density, INFERNO colormap with 99th percentile contrast clipping
   - PNGs saved locally, uploaded to Supabase `results` bucket
   - Controlled by `config.generate_heatmaps` flag (default: True)

4. **Post-processing**:
   - AI scouting report (`backend/pipeline/scouting.py`; model set in `config.py`)
   - Convert to browser-streamable MP4 (ffmpeg with `+faststart`)
   - Upload to Supabase storage
   - One `complete_match_processing` call writes every result and marks the recording done

**Database writes**: every write goes through `backend/pipeline/attempts.py` and is accepted only while
the run's attempt id (claimed by `/api/trigger-process`) is current. If the recording was reprocessed,
deleted, or reaped as stale, `report()` raises `AttemptSuperseded` and the run stops. Never write to
`matches` directly from the worker.

**Video Requirements**:
- Format: MP4
- Resolution: Automatically resized to 1280x720 if needed
- Input videos are downloaded from Supabase `raw-videos` bucket
- Output videos are uploaded to Supabase `results` bucket

## Supabase Schema

The schema is defined only by `supabase/migrations/` (see `supabase/README.md` for the schema overview,
the processing state machine, and the production runbook). Never change the remote project by hand;
add a migration, run `supabase/tests/run_db_tests.sh`, and check the remote with
`python -m backend.tools.check_schema`.

- `matches` - one row per recording: status (`pending` / `processing` / `done` / `failed`), progress,
  attempt columns, results (counts, shots, rallies, summaries, scouting report), Storage paths
  (must start with `<id>/`), notes/keypoints (jsonb), favorites
- `players` - rosters (`user_id`) and the read-only template roster (`user_id IS NULL`)
- State transitions are database functions executable by `service_role` only: `claim_match_processing`,
  `report_match_progress`, `complete_match_processing`, `fail_match_processing`,
  `reap_stale_processing`, `expire_stale_pending`, `delete_player`

**Storage Buckets**:
- `raw-videos` - Uploaded input videos
- `results` - Processed output videos and heatmap PNGs, one folder per processing run: `{match_id}/runs/{attempt_id}/processed.mp4`, `bounce_heatmap.png`, `player_heatmap.png`, `player_shot_map.png` (recordings completed before 2026-12-24 keep `{match_id}/processed.mp4` etc. until reprocessed). Upload, completion, and cleanup go through `backend/pipeline/publish.py`; never write fixed per-recording keys.

## Common Patterns

### Adding a new detection model
1. Create model wrapper class in `backend/models/` following existing patterns
2. Initialize model in `run_pipeline()` with weights path
3. Add inference calls in appropriate pipeline pass
4. Update drawing functions in `backend/vision/drawing.py` if visualization needed

### Adding a new frontend page
1. Create route directory in `frontend/web/app/`
2. Add `page.tsx` with default export
3. Use shadcn/ui components from `components/ui/`
4. Follow existing patterns for Supabase data fetching

### Modal deployment notes
- Modal requires all dependencies in `requirements.txt`
- Local code is synced via `.add_local_python_source("backend")`
- Weights must be added via `.add_local_dir()` during image build
- GPU is required for inference (currently using A10G)
- Secrets managed via Modal dashboard (supabase-secrets)
