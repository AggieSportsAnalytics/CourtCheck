"""Run the pipeline on a Modal A10G with the production image, without deploying.

Uploads a local clip to an ephemeral app built from backend/app.py's image and
secrets, runs `run_pipeline(local_mode=True)` (no database or Storage writes),
and prints device, timings, counts, and whether a scouting report was written.
Use it to check a deploy candidate on real hardware before `modal deploy`.

    modal run backend/tools/gpu_smoke.py --video path/to/clip.mp4

Keep clips short (seconds to a few minutes); GPU time is billed.
"""

from __future__ import annotations

import os
import time

import modal

from backend.app import image

app = modal.App("courtcheck-gpu-smoke")


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("openai-secrets")],
)
def run_clip(video: bytes, filename: str) -> dict:
    import tempfile
    import uuid

    import torch

    from backend.pipeline.run import run_pipeline

    path = os.path.join(tempfile.mkdtemp(), os.path.basename(filename))
    with open(path, "wb") as f:
        f.write(video)
    started = time.monotonic()
    result = run_pipeline(path, str(uuid.uuid4()), local_mode=True)
    events = result.get("events") or {}
    return {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seconds": round(time.monotonic() - started, 1),
        "status": result.get("status"),
        "meta": result.get("meta"),
        "strokes": len(events.get("strokes") or []),
        "bounces": len(events.get("bounces") or []),
        "rallies": len(events.get("rallies") or []),
        "output_bytes": os.path.getsize(result["output_file"]) if result.get("output_file") else 0,
    }


@app.local_entrypoint()
def main(video: str):
    with open(video, "rb") as f:
        data = f.read()
    print(f"Uploading {len(data) / 1e6:.1f} MB to an ephemeral A10G run...")
    for key, value in run_clip.remote(data, os.path.basename(video)).items():
        print(f"{key}: {value}")
