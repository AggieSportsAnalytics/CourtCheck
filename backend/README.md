## Processing attempts and database writes
`/api/trigger-process` claims a processing attempt with `claim_match_processing` and calls the Modal webhook (`process_video` in `app.py`), which checks the secret and payload, queues the GPU job (`process_recording`), and answers 202. Every write the worker makes goes through `pipeline/attempts.py` and is accepted only while that attempt is the recording's current one; otherwise `report()` raises `AttemptSuperseded` and the run stops without writing. Results are uploaded into the run's own Storage folder (`results/<match id>/runs/<attempt id>/`) and recorded in one `complete_match_processing` call, both through `pipeline/publish.py`. Stale runs are failed by the database (`supabase/README.md`); `python -m backend.tools.reap_stuck_processing` inspects them.

## Running the worker without Modal
- `python -m backend.tools.local_worker` serves the webhook contract on `http://127.0.0.1:8787` and runs the GPU job's code on this machine's CPU against a local Supabase stack (`supabase start`); it refuses hosted projects. Setup: `frontend/web/scripts/e2e/README.md`.
- `modal run backend/tools/gpu_smoke.py --video <clip>` runs the pipeline on a Modal A10G with the production image, without deploying and without database writes (`local_mode`). Use it to check a deploy candidate.

## Scouting report
`pipeline/scouting.py` generates the six-section report through the OpenAI Responses API with a strict JSON schema and stores it as numbered text. The model is configured only in `pipeline/config.py` (`DEFAULT_SCOUTING_MODEL`, overridable with `SCOUTING_REPORT_MODEL`); if it gives no report, the fallback model (`DEFAULT_SCOUTING_FALLBACK_MODEL`, `SCOUTING_REPORT_FALLBACK_MODEL`; empty disables) is asked once. Compare candidates with `eval/scouting/` before changing either.

## Camera identification
Camera selection follows: explicit config → auto-identify → filename hint → detected homography.
Automatic matching uses median NCC of normalized 96×54 grayscale thumbnails across five startup frames: at least 0.75 correlation and a 0.12 lead over the runner-up, configured in `PipelineConfig`.
Detector-vs-detector keypoints (at least 10 shared points) are a recorded cross-check only. Only courts 2, 4, and 6 have fingerprints; both court-1 setups require explicit config or a recognized filename hint.
Add a court with `python3 -m backend.tools.calibrate_court --image <frame> --camera-id <id>`, save its reference frame under `calibration_frames/`, and add its camera ID and frame filename to `camera_fingerprints.json`.
Validate locally with `python3 -m backend.tools.identify_camera <video-or-image> [more...] --frames 5 --json` (CPU; requires model weights).
