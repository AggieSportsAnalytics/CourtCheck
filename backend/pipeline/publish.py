"""Publish one run's results: upload its files into the run's own Storage
folder, then mark the recording done with them in one statement.

A run that is superseded (reprocessed, reaped, or deleted) at any point can
neither overwrite nor replace the files of the run that took its place: its
uploads land in its own folder (backend/pipeline/artifacts.py), completion is
guarded by its attempt id (backend/pipeline/attempts.py), and the database
accepts only result paths inside the completing attempt's folder
(supabase/migrations/20261224000000_processing_run_storage.sql).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from backend.pipeline import artifacts
from backend.pipeline.attempts import AttemptSuperseded, ProcessingAttempt

Uploader = Callable[[str], Mapping[str, "str | None"]]


def publish_run(storage: Any, attempt: ProcessingAttempt, upload: Uploader,
                results: Mapping[str, Any]) -> dict[str, str | None]:
    """Upload this run's files and complete its attempt with them.

    ``upload(folder)`` stores the files in ``folder`` and returns their Storage
    keys under the ``artifacts.ARTIFACT_COLUMNS`` names (raising if the video
    could not be stored). Returns those keys once the row references them.

    Raises AttemptSuperseded if the attempt stopped being current. On any
    failure the run's own uploads are removed (files the row references are
    kept) and the error propagates. On success the files of the run this one
    replaced are removed.
    """
    folder = artifacts.run_folder(attempt.match_id, attempt.attempt_id)
    try:
        stored = upload(folder)
        uploaded = {column: stored.get(column) for column in artifacts.ARTIFACT_COLUMNS}
        # Only the current attempt can change these columns, so the files they
        # point at now are exactly the ones this run replaces.
        try:
            replaced = attempt.artifact_paths()
        except Exception as exc:
            replaced = set()
            print(f"[Storage] Could not read the files this run replaces ({type(exc).__name__}: {exc}); "
                  "leaving them for cleanup_storage --safe", flush=True)
        if not attempt.complete({**results, **uploaded}):
            raise AttemptSuperseded(f"attempt {attempt.attempt_id[:8]} ended before its results were saved")
    except BaseException:
        _discard_own_uploads(storage, attempt, folder)
        raise
    artifacts.discard_replaced(storage, replaced, artifacts.referenced_paths(uploaded))
    return uploaded


def _discard_own_uploads(storage: Any, attempt: ProcessingAttempt, folder: str) -> None:
    try:
        referenced = attempt.artifact_paths()
    except Exception as exc:
        print(f"[Storage] Could not confirm {folder} is unreferenced ({type(exc).__name__}: {exc}); "
              "leaving it for cleanup_storage --safe", flush=True)
        return
    try:
        artifacts.discard_run(storage, attempt.match_id, attempt.attempt_id, referenced)
    except Exception as exc:  # never mask the error that brought us here
        print(f"[Storage] Cleanup of {folder} failed ({type(exc).__name__}: {exc})", flush=True)
