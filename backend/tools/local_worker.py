"""Local stand-in for the Modal webhook, for development and end-to-end tests.

Serves the contract of `process_video` in backend/app.py on
http://127.0.0.1:8787: checks the bearer secret and the payload, answers 202,
and queues the GPU job's own code (`process_recording`) on a single background
thread on this machine (CPU), against the Supabase project in SUPABASE_URL,
which must be a local stack (`supabase start`).

    export SUPABASE_URL=http://127.0.0.1:54321 SUPABASE_SERVICE_ROLE_KEY=<local service key>
    export MODAL_WEBHOOK_SECRET=<anything> OPENAI_API_KEY=<optional: scouting reports>
    python -m backend.tools.local_worker

Then start the Next.js app with MODAL_FUNCTION_URL=http://127.0.0.1:8787/ and
the same MODAL_WEBHOOK_SECRET (README, "Local development setup").
"""

from __future__ import annotations

import hmac
import json
import os
import queue
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

LOCAL_HOSTS = ("127.0.0.1", "localhost")
PORT = int(os.environ.get("LOCAL_WORKER_PORT", "8787"))


def _require_local_environment() -> str:
    if urlparse(os.environ.get("SUPABASE_URL", "")).hostname not in LOCAL_HOSTS:
        sys.exit("SUPABASE_URL must point at a local Supabase stack (http://127.0.0.1:54321); "
                 "this worker never runs against a hosted project.")
    if not os.environ.get("SUPABASE_SERVICE_ROLE_KEY"):
        sys.exit("SUPABASE_SERVICE_ROLE_KEY is required (supabase status -o env).")
    secret = os.environ.get("MODAL_WEBHOOK_SECRET", "")
    if not secret:
        sys.exit("MODAL_WEBHOOK_SECRET is required; use the same value as the Next.js app.")
    return secret


def main() -> None:
    secret = _require_local_environment()
    # Ultralytics sets OMP_NUM_THREADS=1 on import unless it is already set,
    # which leaves CPU inference on one core; this worker has no GPU.
    os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
    from backend.app import _parse_payload, process_recording

    run_job = process_recording.local  # runs the GPU job's code in this process
    jobs: "queue.Queue[tuple[str, str, str]]" = queue.Queue()

    def work() -> None:
        while True:
            match_id, file_key, attempt_id = jobs.get()
            try:
                result = run_job(match_id, file_key, attempt_id)
                print(f"[LocalWorker] attempt {attempt_id[:8]} finished: {result.get('status')}", flush=True)
            except Exception:  # Modal would mark the call failed; the job already failed its attempt
                print(f"[LocalWorker] attempt {attempt_id[:8]} raised:\n{traceback.format_exc()}", flush=True)
            finally:
                jobs.task_done()

    threading.Thread(target=work, name="local-gpu-job", daemon=True).start()

    class Webhook(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802 (http.server naming)
            if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {secret}"):
                return self._send(401, {"detail": "Unauthorized"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                match_id, file_key, attempt_id = _parse_payload(json.loads(self.rfile.read(length) or b"null"))
            except (ValueError, TypeError):
                return self._send(400, {"error": "Invalid recording ID, attempt, or storage key."})
            jobs.put((match_id, file_key, attempt_id))
            print(f"[Dispatch] attempt {attempt_id[:8]} for {match_id[:8]} queued locally "
                  f"({jobs.qsize()} waiting)", flush=True)
            return self._send(202, {"status": "queued", "call_id": f"local-{attempt_id[:8]}"})

        def log_message(self, fmt: str, *args) -> None:
            print(f"[LocalWorker] {self.address_string()} {fmt % args}", flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", PORT), Webhook)
    print(f"[LocalWorker] webhook on http://127.0.0.1:{PORT}/ -> {os.environ['SUPABASE_URL']}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
