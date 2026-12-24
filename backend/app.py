import hmac
import os
import tempfile
import time
import uuid
import modal
import requests
from fastapi import Request, HTTPException
from fastapi.responses import JSONResponse

app = modal.App("tennis-modal")

def download_model_weights():
    """Pre-download pretrained weights during image build so they're cached."""
    import torchvision
    from ultralytics import YOLO
    # Court keypoint detector backbone
    torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    # Legacy stroke classifier backbone (kept in case stroke_classifier_weights.pth is present)
    torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
    # YOLOv8m-Pose for player tracking + keypoint extraction (~3x faster than yolov8x)
    YOLO("yolov8m-pose.pt")  # auto-downloads to ultralytics cache

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(
        "libgl1",       # Required for OpenCV
        "libglib2.0-0", # often needed with OpenCV
        "ffmpeg",       # needed for video writing
        "libgomp1",     # OpenMP runtime (required by catboost)
    )
    # Unbuffered stdout — without this, every print() in run.py sits in Python's
    # 4KB stdout buffer instead of streaming to Modal's log viewer. This is why
    # [Progress] X% lines have not been appearing in Modal logs despite the
    # Supabase writes succeeding — the writes happen, the prints don't reach us.
    .env({"PYTHONUNBUFFERED": "1"})
    .pip_install_from_requirements("requirements.txt")
    .run_function(download_model_weights)
    .add_local_python_source("backend")
    .add_local_dir(
        "backend/weights",
        remote_path="/root/backend/weights"
    )
    .add_local_dir(
        "backend/calibration_frames",
        remote_path="/root/backend/calibration_frames"
    )
)

# The webhook only authenticates, validates, and queues the GPU job, so it needs
# no GPU, models, or database access: a small image that answers in about a second.
web_image = modal.Image.debian_slim(python_version="3.10").pip_install(
    "fastapi[standard]>=0.137.0", "requests>=2.34.2"
)


def _parse_payload(payload) -> tuple[str, str, str]:
    """Validate the webhook body; returns (match_id, file_key, attempt_id)."""
    if not isinstance(payload, dict):
        raise ValueError("Expected an object")
    match_id = payload.get("match_id")
    file_key = payload.get("file_key")
    attempt_id = payload.get("attempt_id")
    if not isinstance(match_id, str):
        raise ValueError("Missing recording ID")
    uuid.UUID(match_id)
    if not isinstance(attempt_id, str):
        raise ValueError("Missing processing attempt")
    uuid.UUID(attempt_id)
    if not isinstance(file_key, str) or not file_key.startswith(f"{match_id}/"):
        raise ValueError("Storage key does not belong to the recording")
    if any(part in ("", ".", "..") for part in file_key.split("/")):
        raise ValueError("Invalid storage key")
    return match_id, file_key, attempt_id


@app.function(image=web_image, secrets=[modal.Secret.from_name("webhook-secret")])
@modal.fastapi_endpoint(method="POST")
async def process_video(request: Request):
    """Webhook for /api/trigger-process: queue one processing attempt.

    Answers 202 as soon as the GPU job is queued, so the caller learns whether
    the attempt started instead of holding a connection open for the whole run.
    """
    auth_header = request.headers.get("Authorization", "")
    expected_secret = os.environ.get("MODAL_WEBHOOK_SECRET", "")
    # hmac.compare_digest avoids the byte-by-byte short-circuit that lets a
    # network-adjacent attacker enumerate the secret via response timing.
    if not expected_secret or not hmac.compare_digest(
        auth_header, f"Bearer {expected_secret}"
    ):
        raise HTTPException(status_code=401, detail="Unauthorized")

    try:
        match_id, file_key, attempt_id = _parse_payload(await request.json())
    except (ValueError, TypeError):
        return JSONResponse({"error": "Invalid recording ID, attempt, or storage key."}, status_code=400)

    try:
        call = await process_recording.spawn.aio(match_id, file_key, attempt_id)
    except Exception as exc:
        print(f"[Dispatch] could not queue attempt {attempt_id[:8]} for {match_id[:8]}: "
              f"{type(exc).__name__}: {exc}", flush=True)
        return JSONResponse({"error": "Processing could not be queued."}, status_code=503)
    print(f"[Dispatch] attempt {attempt_id[:8]} for {match_id[:8]} queued as {call.object_id}", flush=True)
    return JSONResponse({"status": "queued", "call_id": call.object_id}, status_code=202)


# On an A10G the pipeline takes about 4.7x the recording's length at 30 fps (a
# 2-minute 1080p clip took 567 s on 2026-12-24) and about twice that at 60 fps,
# so the 15-minute upload cap (frontend/web/hooks/useVideoUpload.ts) needs up to
# ~2.5 hours. A run that stops reporting progress is failed by the database
# after 20 minutes and stops at its next write; a hung process still holds the
# GPU until this timeout.
GPU_JOB_TIMEOUT_SECONDS = 3 * 60 * 60


@app.function(
    image=image,
    gpu="A10G",
    timeout=GPU_JOB_TIMEOUT_SECONDS,
    secrets=[
        modal.Secret.from_name("supabase-secrets"),
        modal.Secret.from_name("openai-secrets"),
    ]
)
def process_recording(match_id: str, file_key: str, attempt_id: str) -> dict:
    """GPU job for one processing attempt: download the upload and run the pipeline."""
    from backend.pipeline.attempts import AttemptSuperseded, ProcessingAttempt

    print(f"[Job] attempt {attempt_id[:8]} for {match_id[:8]} started", flush=True)
    # Not "attempt": the download retry loop below already uses that name.
    run_attempt = None

    def _stage(stage: str, progress: float) -> None:
        """Write an early-stage breadcrumb so the UI shows what's happening
        during the 15-90s between the trigger-process webhook and
        run_pipeline's heartbeat (cold start, download, imports). Raises
        AttemptSuperseded if this attempt is no longer current."""
        run_attempt.report(progress, stage)
        print(f"[Stage] {stage} ({progress:.3f})", flush=True)

    try:
        from supabase import create_client

        supabase = create_client(
            os.environ["SUPABASE_URL"],
            os.environ["SUPABASE_SERVICE_ROLE_KEY"],
        )
        run_attempt = ProcessingAttempt(supabase, match_id, attempt_id)

        _stage("Downloading recording", 0.008)

        # Download video — preserve original filename so _resolve_camera_id can detect court number.
        # Supabase storage occasionally returns 504 Gateway Timeout under load; retry with a
        # fresh signed URL on each attempt (the URL itself is fine, but a fresh one is cheap insurance).
        original_name = os.path.basename(file_key)
        video_path = os.path.join(tempfile.gettempdir(), original_name)

        download_attempts = 4
        last_exc = None
        for attempt in range(1, download_attempts + 1):
            try:
                signed = supabase.storage.from_("raw-videos").create_signed_url(
                    file_key,
                    expires_in=3600,
                )
                signed_url = signed["signedUrl"]

                # (connect, read) timeouts. Most stalls are read-side; 300s read covers
                # multi-GB clips at typical CDN throughput while still failing fast on dead links.
                with requests.get(signed_url, stream=True, timeout=(15, 300)) as r:
                    r.raise_for_status()
                    with open(video_path, "wb") as f:
                        for chunk in r.iter_content(64 * 1024):
                            if chunk:
                                f.write(chunk)
                break  # success
            except (requests.exceptions.HTTPError,
                    requests.exceptions.ConnectionError,
                    requests.exceptions.ChunkedEncodingError,
                    requests.exceptions.Timeout) as exc:
                last_exc = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                # 4xx (other than 408/429) are real errors — don't retry
                if status is not None and 400 <= status < 500 and status not in (408, 429):
                    raise
                if attempt == download_attempts:
                    raise
                backoff = min(60, 2 ** attempt)  # 2s, 4s, 8s, 16s (cap 60s)
                print(f"[download] attempt {attempt}/{download_attempts} failed ({type(exc).__name__}: {exc}); retrying in {backoff}s")
                time.sleep(backoff)
        else:
            # Should be unreachable — loop either breaks on success or raises on final attempt.
            if last_exc is not None:
                raise last_exc

        _stage("Loading models", 0.012)

        from backend.pipeline.run import run_pipeline
    except AttemptSuperseded as exc:
        print(f"[Stage] not starting: {exc}", flush=True)
        return {"status": "superseded", "results_path": None}
    except Exception:
        if run_attempt is not None:
            run_attempt.fail("Processing could not start. Press Reprocess to try again.")
        raise

    result = run_pipeline(video_path, match_id, attempt_id=attempt_id)

    return result


@app.local_entrypoint()
def test_local(video: str = "", output: str = "output.mp4"):
    """
    Local test entrypoint — runs the pipeline in local_mode (no Supabase upload).

    Usage:
        modal run backend/app.py --video path/to/video.mp4
        modal run backend/app.py --video path/to/video.mp4 --output result.mp4
    """
    import uuid
    import shutil
    from backend.pipeline.run import run_pipeline

    if not video:
        print("ERROR: Provide a video path with --video path/to/video.mp4")
        return

    match_id = str(uuid.uuid4())
    print(f"\n🎾 Running pipeline locally (local_mode=True)")
    print(f"   Video:    {video}")
    print(f"   Output:   {output}")
    print(f"   Match ID: {match_id}\n")

    result = run_pipeline(video_path=video, match_id=match_id, local_mode=True)

    out_file = result.get("output_file")
    if out_file and __import__("os").path.exists(out_file):
        shutil.copy(out_file, output)
        print(f"\n✅ Done! Output saved to: {output}")
    else:
        print(f"\n⚠️  Pipeline finished but output file not found.")
