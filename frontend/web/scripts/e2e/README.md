# End-to-end tests on a local stack

`local-workflow.mjs` drives the real app in a browser (Playwright) through the
whole workflow, upload to results, and checks the database and Storage after
each step. Everything runs on this machine: a local Supabase stack, the Next.js
app, and `backend.tools.local_worker` (the Modal GPU job's code, on the CPU).
The scripts refuse any hosted URL.

What it covers: sign-up and onboarding, a roster player, upload to Storage,
the processing-run claim, a duplicate start refused while processing, a page
refresh during processing, completion with results in the run's own Storage
folder, the recording page (signed video URL, statistics, scouting report or
its empty state), revisiting from the list, reprocessing (new attempt; the
previous run's files deleted), another coach blocked by the API, RLS, and
Storage, a failed upload, a file that is not a video (refused by the upload
page; sent through the API instead, the run fails with a coach-readable error),
a recording with no rally, a recording processed before per-run storage (plays,
then reprocesses cleanly), deleting a recording and a player (every stored file
removed), a revoked session, and no unexpected browser console errors.
Not covered here: Google sign-in, email delivery, and Modal itself
(`backend/tools/gpu_smoke.py` runs the pipeline on a Modal A10G).

## Run it

```bash
# 1. Database, Auth, Storage (Docker; applies every migration)
supabase start
supabase status -o env      # API_URL, ANON_KEY, SERVICE_ROLE_KEY

# 2. Worker (CPU; ~5 minutes for a 15-second clip)
export SUPABASE_URL=http://127.0.0.1:54321 SUPABASE_SERVICE_ROLE_KEY=<SERVICE_ROLE_KEY>
export MODAL_WEBHOOK_SECRET=<any random string> OPENAI_API_KEY=<optional>
python -m backend.tools.local_worker

# 3. App, built against the local stack (shell variables override .env.local)
cd frontend/web
export NEXT_PUBLIC_SUPABASE_URL=http://127.0.0.1:54321 SUPABASE_URL=http://127.0.0.1:54321 \
  NEXT_PUBLIC_SUPABASE_ANON_KEY=<ANON_KEY> SUPABASE_SERVICE_ROLE_KEY=<SERVICE_ROLE_KEY> \
  MODAL_FUNCTION_URL=http://127.0.0.1:8787/ MODAL_WEBHOOK_SECRET=<same secret> \
  NEXT_PUBLIC_APP_URL=http://localhost:3000
npx next build && npx next start -H 127.0.0.1 -p 3000

# 4. The suite (another terminal, in frontend/web)
E2E_BASE=http://127.0.0.1:3000 E2E_SUPABASE_URL=http://127.0.0.1:54321 \
E2E_SUPABASE_ANON_KEY=<ANON_KEY> E2E_SUPABASE_SERVICE_ROLE_KEY=<SERVICE_ROLE_KEY> \
E2E_CLIP=<10-20 s tennis clip>.mp4 E2E_EMPTY_CLIP=<5 s clip with no rally>.mp4 \
E2E_CORRUPT_CLIP=<a text file renamed .mp4> \
node scripts/e2e/local-workflow.mjs
```

Use clips you are allowed to process locally and keep them out of the
repository. Each run signs up new `example.test` accounts; `supabase db reset`
clears everything. The suite needs about 30 minutes on a laptop CPU, almost all
of it in the four pipeline runs; `E2E_PROCESS_TIMEOUT_MS` raises the per-run
limit (default 25 minutes).

The output lists every step as PASS, FAIL (with the reason), or SKIP (an
earlier step it depends on failed), and the exit code is non-zero unless every
step passed.
