"""Unit tests for backend/tools/check_schema.py (no network)."""

import copy

from backend.tools.check_schema import EXPECTED_COLUMNS, EXPECTED_FUNCTIONS, compare

_FORMATS = {"integer": "int32", "bigint": "int64"}  # how PostgREST reports these


def _spec():
    return {
        "definitions": {
            table: {"properties": {col: {"format": _FORMATS.get(fmt, fmt)} for col, fmt in cols.items()}}
            for table, cols in EXPECTED_COLUMNS.items()
        },
        "paths": {f"/rpc/{fn}": {} for fn in EXPECTED_FUNCTIONS},
    }


def test_matching_schema_has_no_problems():
    assert compare(_spec()) == []


def test_reports_drift_the_way_production_had_it():
    spec = copy.deepcopy(_spec())
    spec["definitions"]["matches"]["properties"]["notes"]["format"] = "text"
    del spec["definitions"]["matches"]["properties"]["camera_id"]
    del spec["paths"]["/rpc/claim_match_processing"]
    del spec["definitions"]["rate_limit_events"]
    assert compare(spec) == [
        "column matches.notes is text, expected jsonb",
        "column matches.camera_id is missing",
        "table rate_limit_events is missing",
        "function claim_match_processing() is missing (or not executable by service_role)",
    ]
