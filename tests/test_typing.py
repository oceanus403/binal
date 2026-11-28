"""Consumer-facing static typing tests.

Runs Pyright -- the project's type checker -- over small consumer
code files in ``tests/typing/fixtures`` that use only the public API
(``import binal``), and asserts the expected errors and inferred
types. The valid fixtures must pass with the expected inferred types;
each invalid fixture must produce a Pyright error.

Pyright runs once per session over all fixtures; the diagnostics are
partitioned by file. The fixture files are not collected as tests
(they are not named ``test_*.py``) and are not executed here except
for the valid ones, which are also run to guard against fixtures
drifting into runtime-invalid code.
"""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

TYPING_DIR = Path(__file__).parent / "typing"
FIXTURES = TYPING_DIR / "fixtures"

# Fixture -> {revealed name: expected type string}.
VALID_FIXTURES: dict[str, dict[str, str]] = {
    "valid_packet.py": {
        "packet": "Packet",
        "positional": "Packet",
        "parser": "IncrementalParser[Packet]",
        "packets": "list[Packet]",
        "decoded_partial": "Packet",
        "consumed": "int",
    },
    "valid_derived.py": {
        "framed": "Framed",
        "framed.magic": "bytes",
        "framed.length": "int",
        "framed.reserved": "bytes",
        "framed.checksum": "int",
        "counted": "Counted",
        "counted.count": "int",
        "counted.items": "list[int]",
        "with_offset": "WithOffset",
        "with_offset.offset": "int",
    },
    "valid_conditional.py": {
        "absent": "Conditional",
        "absent.timestamp": "int | None",
        "present": "Conditional",
    },
    "valid_context.py": {
        "record": "Record",
        "record.flags": "RecordFlags",
        "record.mode": "int",
        "decoded": "Record",
        "decoded_mapped": "Record",
        "encoded": "bytes",
    },
    "valid_sudoku.py": {
        "step": "TraceStep",
        "step.op": "TraceOp",
        "puzzle": "Puzzle",
        "puzzle.flags": "RecordFlags",
        "puzzle.mask": "list[bool]",
        "puzzle.clues": "list[int]",
        "decoded": "Puzzle",
        "entry": "IndexEntry",
        "entry.flags": "RecordFlags",
    },
}

# Fixture -> substring expected in the Pyright error message.
INVALID_FIXTURES: dict[str, str] = {
    "invalid_wrong_type.py": 'cannot be assigned to parameter "version"',
    "invalid_unknown_kwarg.py": 'No parameter named "unknown"',
    "invalid_missing_required.py": 'Arguments missing for parameters "version", "payload"',
    "invalid_derived_kwarg.py": 'No parameter named "length"',
    "invalid_context_wrong_type.py": 'cannot be assigned to parameter "flags"',
    "invalid_context_missing.py": 'Arguments missing for parameters "flags", "kind"',
}


@lru_cache(maxsize=1)
def _diagnostics_by_file() -> dict[str, list[dict[str, object]]]:
    """Run Pyright once over all fixtures; return diagnostics by file."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pyright",
            "--outputjson",
            "--pythonpath",
            sys.executable,
            *[str(path) for path in sorted(FIXTURES.glob("*.py"))],
        ],
        cwd=TYPING_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            "pyright produced no JSON output "
            f"(stdout={result.stdout!r} stderr={result.stderr!r})"
        ) from exc
    by_file: dict[str, list[dict[str, object]]] = {}
    for diag in payload.get("generalDiagnostics", []):
        by_file.setdefault(Path(str(diag["file"])).name, []).append(diag)
    return by_file


def _errors(fixture: str) -> list[dict[str, object]]:
    return [
        diag
        for diag in _diagnostics_by_file().get(fixture, [])
        if diag.get("severity") == "error"
    ]


def _infos(fixture: str) -> list[dict[str, object]]:
    return [
        diag
        for diag in _diagnostics_by_file().get(fixture, [])
        if diag.get("severity") == "information"
    ]


@pytest.mark.parametrize(
    ("fixture", "expected_types"),
    sorted(VALID_FIXTURES.items()),
    ids=sorted(VALID_FIXTURES),
)
def test_valid_fixture_passes(fixture: str, expected_types: dict[str, str]) -> None:
    errors = _errors(fixture)
    assert errors == [], f"{fixture} has unexpected Pyright errors: {errors}"
    messages = [str(diag.get("message", "")) for diag in _infos(fixture)]
    for name, expected in expected_types.items():
        assert f'Type of "{name}" is "{expected}"' in messages, (
            f"{fixture}: expected reveal_type of {name} to be {expected}; "
            f"got {messages}"
        )


@pytest.mark.parametrize(
    ("fixture", "expected_substring"),
    sorted(INVALID_FIXTURES.items()),
    ids=sorted(INVALID_FIXTURES),
)
def test_invalid_fixture_fails(fixture: str, expected_substring: str) -> None:
    errors = _errors(fixture)
    assert errors, f"{fixture} produced no Pyright error"
    assert any(expected_substring in str(diag.get("message", "")) for diag in errors), (
        f"{fixture}: expected a Pyright error containing "
        f"{expected_substring!r}; got {[d.get('message') for d in errors]}"
    )


@pytest.mark.parametrize("fixture", sorted(VALID_FIXTURES), ids=sorted(VALID_FIXTURES))
def test_valid_fixture_runs(fixture: str) -> None:
    # The valid fixtures are real consumer code: they must also run.
    runpy.run_path(str(FIXTURES / fixture), run_name="__not_main__")
