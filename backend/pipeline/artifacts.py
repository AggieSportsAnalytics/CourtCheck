"""Storage layout for the files one processing run produces, and their clean-up.

Every run (processing attempt) writes its results only to its own folder in the
``results`` bucket::

    <match id>/runs/<attempt id>/processed.mp4
    <match id>/runs/<attempt id>/bounce_heatmap.png
    <match id>/runs/<attempt id>/player_heatmap.png
    <match id>/runs/<attempt id>/player_shot_map.png

so a run that was superseded while uploading can never overwrite the files of
the run that replaced it, and ``complete_match_processing`` refuses paths outside
the completing attempt's folder
(supabase/migrations/20261224000000_processing_run_storage.sql). Recordings
completed before this layout keep their ``<match id>/<file>`` keys, which stay
valid until a new run replaces them.

Clean-up is best effort and never deletes a file the recording row references:
a run that fails or is superseded removes its own folder, and a run that
completes removes the files of the run it replaced. Anything left behind (a
worker killed mid-upload, or a heatmap upload still finishing after the video
upload failed) is swept by ``python -m backend.tools.cleanup_storage --safe``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

RESULTS_BUCKET = "results"
ARTIFACT_COLUMNS = ("results_path", "bounce_heatmap_path", "player_heatmap_path", "player_shot_map_path")
_LIST_PAGE = 100


def run_folder(match_id: str, attempt_id: str) -> str:
    """The Storage folder that belongs to one processing attempt."""
    if not match_id or not attempt_id or "/" in match_id or "/" in attempt_id:
        raise ValueError("match_id and attempt_id must be non-empty ids")
    return f"{match_id}/runs/{attempt_id}"


def referenced_paths(row: Mapping[str, Any] | None) -> set[str]:
    """Storage keys a recording row points at."""
    if not row:
        return set()
    return {row[c] for c in ARTIFACT_COLUMNS if row.get(c)}


def list_files(storage: Any, folder: str, bucket: str = RESULTS_BUCKET) -> list[str]:
    """Keys of the files directly inside ``folder`` (Storage lists one level)."""
    keys: list[str] = []
    offset = 0
    while True:
        page = storage.from_(bucket).list(folder, {"limit": _LIST_PAGE, "offset": offset}) or []
        keys += [f"{folder}/{entry['name']}" for entry in page if entry.get("id")]
        if len(page) < _LIST_PAGE:
            return keys
        offset += _LIST_PAGE


def remove_files(storage: Any, keys: Iterable[str], bucket: str = RESULTS_BUCKET) -> list[str]:
    """Delete ``keys``; log and swallow errors (clean-up must not fail a run)."""
    keys = sorted(set(keys))
    if not keys:
        return []
    try:
        storage.from_(bucket).remove(keys)
    except Exception as exc:
        print(f"[Storage] Could not remove {len(keys)} file(s) from {bucket} "
              f"({type(exc).__name__}: {exc}); cleanup_storage --safe will sweep them", flush=True)
        return []
    print(f"[Storage] Removed {len(keys)} file(s) from {bucket}: {', '.join(keys)}", flush=True)
    return keys


def discard_run(storage: Any, match_id: str, attempt_id: str, referenced: set[str]) -> list[str]:
    """Remove this run's own uploads, except any file the row references."""
    folder = run_folder(match_id, attempt_id)
    try:
        keys = list_files(storage, folder)
    except Exception as exc:
        print(f"[Storage] Could not list {folder} ({type(exc).__name__}: {exc}); leaving it for the sweep",
              flush=True)
        return []
    return remove_files(storage, (k for k in keys if k not in referenced))


def discard_replaced(storage: Any, previous: set[str], current: set[str]) -> list[str]:
    """After a run completes, remove the files of the run it replaced."""
    return remove_files(storage, previous - current)
