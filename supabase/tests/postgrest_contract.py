"""Contract test: the database functions as seen through PostgREST.

The Modal worker (Python, postgrest-py) and the Vercel API routes (TypeScript,
postgrest-js) call the 2026-12-23 functions through Supabase's PostgREST. This
builds the schema in a throwaway Postgres, serves it with a real PostgREST
binary, and checks the exact calls and response shapes the code relies on:
claim's row shape, boolean heartbeats, completion, guarded failure, the reaper,
delete_player's not-found code, role enforcement, and backend.tools.check_schema
against PostgREST's own schema description.

Optional (needs a PostgREST binary, which CI does not download):
    POSTGREST_BIN=/path/to/postgrest python supabase/tests/postgrest_contract.py
PostgreSQL 15+ binaries must be on PATH; Node runs the postgrest-js half when
frontend/web/node_modules exists.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
JWT_SECRET = "contract-test-secret-at-least-32-characters-long"
PORT_PG, PORT_API = 54332, 54333
OWNER_B = "bbbbbbbb-0000-4000-8000-000000000002"
DONE_MATCH = "30000000-0000-4000-8000-000000000009"


def jwt(role: str, sub: str | None = None) -> str:
    def b64(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode()
    payload = {"role": role, "exp": int(time.time()) + 3600, **({"sub": sub} if sub else {})}
    signing = f"{b64(json.dumps({'alg': 'HS256', 'typ': 'JWT'}).encode())}.{b64(json.dumps(payload).encode())}"
    sig = hmac.new(JWT_SECRET.encode(), signing.encode(), hashlib.sha256).digest()
    return f"{signing}.{b64(sig)}"


def main() -> int:
    binary = os.environ.get("POSTGREST_BIN")
    if not binary:
        print("POSTGREST_BIN not set; skipping the PostgREST contract test.")
        return 0
    work = Path(tempfile.mkdtemp(prefix="cc-pgrst-"))
    env = {**os.environ, "PGHOST": str(work), "PGPORT": str(PORT_PG), "PGUSER": "postgres",
           "PGDATABASE": "cc_api", "PGOPTIONS": "-c client_min_messages=warning"}
    procs = []
    try:
        subprocess.run(["initdb", "-D", str(work / "data"), "-A", "trust", "-U", "postgres"], check=True, capture_output=True)
        subprocess.run(["pg_ctl", "-D", str(work / "data"), "-l", str(work / "pg.log"),
                        "-o", f"-k {work} -c listen_addresses='' -p {PORT_PG}", "start"], check=True, capture_output=True)
        subprocess.run(["createdb", "cc_api"], env=env, check=True)

        def psql(*args: str) -> None:
            subprocess.run(["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", *args], env=env, check=True,
                           stdout=subprocess.DEVNULL)

        psql("-f", str(ROOT / "supabase/tests/harness/supabase_stubs.sql"))
        for f in sorted((ROOT / "supabase/migrations").glob("*.sql")):
            psql("-f", str(f))
        psql("-f", str(ROOT / "supabase/tests/seed.sql"))
        psql("-c", "CREATE ROLE authenticator LOGIN NOINHERIT; GRANT anon, authenticated, service_role TO authenticator;")

        # PostgREST reads PGRST_* settings from its environment, so the test's
        # JWT secret is never written to a config file.
        pgrst_env = {
            **os.environ,
            "PGRST_DB_URI": f"postgresql:///cc_api?host={work}&port={PORT_PG}&user=authenticator",
            "PGRST_DB_SCHEMAS": "public",
            "PGRST_DB_ANON_ROLE": "anon",
            "PGRST_JWT_SECRET": JWT_SECRET,
            "PGRST_SERVER_PORT": str(PORT_API),
        }
        procs.append(subprocess.Popen([binary], env=pgrst_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        base = f"http://localhost:{PORT_API}"
        for _ in range(50):
            try:
                if httpx.get(f"{base}/", timeout=1).status_code < 500:
                    break
            except httpx.HTTPError:
                time.sleep(0.2)

        service = jwt("service_role")
        from postgrest import SyncPostgrestClient
        db = SyncPostgrestClient(base, headers={"Authorization": f"Bearer {service}"})

        # --- worker contract (backend/pipeline/attempts.py, backend/tools/*) ---
        from backend.pipeline.attempts import AttemptSuperseded, ProcessingAttempt
        claimed = db.rpc("claim_match_processing", {"p_match_id": DONE_MATCH, "p_user_id": OWNER_B}).execute().data
        assert isinstance(claimed, list) and set(claimed[0]) == {"attempt_id", "input_path"}, claimed
        attempt_id = claimed[0]["attempt_id"]
        assert db.rpc("claim_match_processing", {"p_match_id": DONE_MATCH, "p_user_id": OWNER_B}).execute().data == []

        attempt = ProcessingAttempt(db, DONE_MATCH, attempt_id, sleep=lambda s: None)
        attempt.report(0.42, "Following the ball and players")
        attempt.update_metadata({"camera_id": "uc_davis_court2", "camera_match": {"best": float("nan")}})
        stale = ProcessingAttempt(db, DONE_MATCH, str(uuid.uuid4()))
        try:
            stale.report(0.5)
            raise AssertionError("stale attempt must be told to stop")
        except AttemptSuperseded:
            pass
        assert stale.fail("late") is False
        run_video = f"{DONE_MATCH}/runs/{attempt_id}/processed.mp4"
        outside = db.rpc("complete_match_processing", {"p_match_id": DONE_MATCH, "p_attempt_id": attempt_id,
                                                       "p_results": {"results_path": f"{DONE_MATCH}/processed.mp4"}})
        try:
            outside.execute()
            raise AssertionError("a result path outside the attempt's folder must be rejected")
        except Exception as exc:  # postgrest.APIError
            assert getattr(exc, "code", None) == "22023", exc
        assert attempt.artifact_paths() == {f"{DONE_MATCH}/processed.mp4"}  # seeded legacy key, still referenced
        assert attempt.complete({"results_path": run_video, "fps": 30.0, "num_frames": 900,
                                 "shots": [{"frame": 1}], "scouting_report": "1) Match Snapshot\nok."}) is True
        assert attempt.complete({"results_path": run_video}) is True  # lost-response retry path
        assert attempt.artifact_paths() == {run_video}
        row = db.table("matches").select("status, progress, shots, camera_id, camera_match").eq("id", DONE_MATCH).single().execute().data
        assert row == {"status": "done", "progress": 1, "shots": [{"frame": 1}], "camera_id": "uc_davis_court2",
                       "camera_match": {"best": None}}, row

        reaped = db.rpc("reap_stale_processing", {"p_stale_after": "20 minutes", "p_match_id": None}).execute().data
        assert isinstance(reaped, list), reaped  # rows are fresh, nothing to reap

        from backend.tools.check_schema import compare
        spec = httpx.get(f"{base}/", headers={"Authorization": f"Bearer {service}",
                                              "Accept": "application/openapi+json"}).json()
        assert compare(spec) == [], compare(spec)

        # --- role enforcement through the API ---
        user = jwt("authenticated", OWNER_B)
        as_user = httpx.post(f"{base}/rpc/claim_match_processing", json={"p_match_id": DONE_MATCH, "p_user_id": OWNER_B},
                             headers={"Authorization": f"Bearer {user}"})
        assert as_user.status_code in (401, 403), as_user.text
        own = httpx.get(f"{base}/matches?select=user_id", headers={"Authorization": f"Bearer {user}"}).json()
        assert own and all(r["user_id"] == OWNER_B for r in own), own
        assert httpx.get(f"{base}/matches?select=id").status_code in (401, 403)  # anon
        print("ok: worker contract via postgrest-py (claim, heartbeat, stale stop, per-run paths, complete, retry, metadata, reaper)")
        print("ok: check_schema reports no drift against PostgREST's schema")
        print("ok: authenticated users cannot call RPCs and only see their own rows; anon is refused")

        # --- API route contract (frontend/web/app/api/*, postgrest-js) ---
        js_lib = ROOT / "frontend/web/node_modules/@supabase/postgrest-js"
        if js_lib.exists():
            script = f"""
import {{ PostgrestClient }} from '{js_lib.as_posix()}/dist/index.mjs';
const db = new PostgrestClient('{base}', {{ headers: {{ Authorization: 'Bearer {service}' }} }});
const assert = (c, m) => {{ if (!c) {{ console.error('FAIL', m); process.exit(1); }} }};
const claim = await db.rpc('claim_match_processing', {{ p_match_id: '30000000-0000-4000-8000-000000000008', p_user_id: '{OWNER_B}' }});
const attempt = claim.data?.[0]?.attempt_id;
assert(!claim.error && attempt, 'claim shape ' + JSON.stringify(claim));
const failed = await db.rpc('fail_match_processing', {{ p_match_id: '30000000-0000-4000-8000-000000000008', p_attempt_id: attempt, p_error: 'x', p_only_if_unstarted: true }});
assert(failed.data === true, 'fail returns boolean true ' + JSON.stringify(failed));
const missing = await db.rpc('delete_player', {{ p_player_id: '20000000-0000-4000-8000-0000000000a1', p_user_id: '{OWNER_B}' }});
assert(missing.error?.code === 'P0002', 'not-owned player code ' + JSON.stringify(missing.error));
const malformed = await db.rpc('delete_player', {{ p_player_id: 'not-a-uuid', p_user_id: '{OWNER_B}' }});
assert(malformed.error?.code === '22P02', 'malformed id code ' + JSON.stringify(malformed.error));
const deleted = await db.rpc('delete_player', {{ p_player_id: '20000000-0000-4000-8000-0000000000b1', p_user_id: '{OWNER_B}' }});
assert(!deleted.error && Array.isArray(deleted.data) && 'results_path' in deleted.data[0], 'delete shape ' + JSON.stringify(deleted));
console.log('ok: API route contract via postgrest-js (claim shape, fail boolean, delete_player rows and error codes)');
"""
            out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
            print(out.stdout.strip() or out.stderr.strip())
            if out.returncode:
                return 1
        print("PostgREST contract test passed.")
        return 0
    finally:
        for p in procs:
            p.terminate()
        subprocess.run(["pg_ctl", "-D", str(work / "data"), "stop", "-m", "fast"], capture_output=True)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
