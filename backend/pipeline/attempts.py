"""Database writes for one processing attempt of a recording.

/api/trigger-process starts an attempt with claim_match_processing() and passes
its id to the Modal worker. Every write the worker makes goes through this class
and is accepted only while that attempt is the recording's current one (see
supabase/migrations/20261223000001_processing_attempts.sql). If the attempt was
superseded by a reprocess, reaped as stale, or the recording was deleted,
report() raises AttemptSuperseded so the worker stops spending GPU time, and
complete()/fail() change nothing.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

from backend.pipeline.artifacts import ARTIFACT_COLUMNS, referenced_paths

COMPLETE_ATTEMPTS = 3


class AttemptSuperseded(RuntimeError):
    """This attempt is no longer the recording's current processing attempt."""


def json_safe(value: Any) -> Any:
    """Convert pipeline output into strict JSON: numpy scalars/arrays become
    Python values and non-finite floats become null (PostgREST rejects NaN)."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "tolist") and callable(value.tolist):  # numpy scalar or array
        return json_safe(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


class ProcessingAttempt:
    def __init__(self, supabase: Any, match_id: str, attempt_id: str,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.supabase = supabase
        self.match_id = match_id
        self.attempt_id = attempt_id
        self._sleep = sleep

    def _rpc(self, name: str, **params: Any) -> Any:
        return self.supabase.rpc(
            name, {"p_match_id": self.match_id, "p_attempt_id": self.attempt_id, **params}
        ).execute().data

    def report(self, progress: float, stage: str | None = None) -> None:
        """Heartbeat with progress (0..1) and an optional stage label.

        A transient database error is logged and ignored: a lost progress tick
        must not fail a run. A definite "not current" answer stops the run.
        """
        try:
            live = self._rpc("report_match_progress", p_progress=round(float(progress), 3), p_stage=stage)
        except Exception as exc:  # network blip, PostgREST 5xx
            print(f"[Attempt] progress write failed ({type(exc).__name__}: {exc}); continuing", flush=True)
            return
        if live is False:
            raise AttemptSuperseded(
                f"attempt {self.attempt_id[:8]} for match {self.match_id[:8]} is no longer current"
            )

    def complete(self, results: dict) -> bool:
        """Write every result column and mark the recording done, atomically.

        Returns False when the attempt is no longer current (results discarded).
        Retries transient errors; a retry after a lost response is recognized as
        the earlier success rather than misread as a superseded attempt.
        """
        payload = json_safe(results)
        last_exc: Exception | None = None
        for attempt in range(1, COMPLETE_ATTEMPTS + 1):
            try:
                if self._rpc("complete_match_processing", p_results=payload):
                    return True
                return self._already_completed()
            except Exception as exc:
                last_exc = exc
                if attempt < COMPLETE_ATTEMPTS:
                    print(f"[Attempt] completion write failed ({type(exc).__name__}: {exc}); retrying", flush=True)
                    self._sleep(2 ** attempt)
        assert last_exc is not None
        raise last_exc

    def _already_completed(self) -> bool:
        row = (
            self.supabase.table("matches")
            .select("status, processing_attempt_id")
            .eq("id", self.match_id)
            .maybe_single()
            .execute()
        )
        data = getattr(row, "data", None) or {}
        return data.get("status") == "done" and data.get("processing_attempt_id") == self.attempt_id

    def artifact_paths(self) -> set[str]:
        """Storage keys the recording row references now (empty if the row is gone).

        Clean-up uses this so it never deletes a file the row points at.
        """
        row = (
            self.supabase.table("matches")
            .select(", ".join(ARTIFACT_COLUMNS))
            .eq("id", self.match_id)
            .maybe_single()
            .execute()
        )
        return referenced_paths(getattr(row, "data", None))

    def fail(self, error: str) -> bool:
        """Mark the recording failed with a coach-readable error, if this attempt is still current."""
        try:
            return bool(self._rpc("fail_match_processing", p_error=error))
        except Exception as exc:
            print(f"[Attempt] could not record failure ({type(exc).__name__}: {exc})", flush=True)
            return False

    def update_metadata(self, values: dict) -> None:
        """Write diagnostic columns (e.g. the camera decision) for this attempt only."""
        (
            self.supabase.table("matches")
            .update(json_safe(values))
            .eq("id", self.match_id)
            .eq("processing_attempt_id", self.attempt_id)
            .execute()
        )
