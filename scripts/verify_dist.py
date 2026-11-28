"""Verify the distributions built by `uv build` before a release publishes them.

Usage: python scripts/verify_dist.py <version>

Checks:
- dist/ contains exactly one wheel and one sdist for the given version
  (nothing else, so stray files can never ship).
- The wheel's METADATA agrees with the version and declares the expected
  Python requirement, license, and author.
- The wheel and the sdist both contain the package's py.typed marker.
- The sdist contains the package sources and project files.
"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path

EXPECTED_FILES = (
    "binal-{version}-py3-none-any.whl",
    "binal-{version}.tar.gz",
)


def fail(message: str) -> None:
    print(f"verify_dist: FAIL: {message}", file=sys.stderr)
    sys.exit(1)


def main(version: str) -> None:
    dist = Path("dist")
    expected = {name.format(version=version) for name in EXPECTED_FILES}
    actual = {path.name for path in dist.iterdir() if path.is_file()}
    # uv build writes a `.gitignore` containing `*` into dist/; that is the
    # only extra file allowed. Anything else is a stray file that must never
    # ship (the v0.1.1 release carried a stray `default.gitignore`).
    allowed_extra = {".gitignore"}
    if not expected <= actual or not actual - expected <= allowed_extra:
        fail(f"dist/ must contain exactly {sorted(expected)}, found {sorted(actual)}")

    wheel_name = f"binal-{version}-py3-none-any.whl"
    wheel = zipfile.ZipFile(dist / wheel_name)
    wheel_names = wheel.namelist()
    dist_info = f"binal-{version}.dist-info"
    metadata = wheel.read(f"{dist_info}/METADATA").decode("utf-8")
    fields: dict[str, str] = {}
    for line in metadata.splitlines():
        if ": " in line:
            key, value = line.split(": ", 1)
            fields.setdefault(key, value)
    if fields.get("Name") != "binal":
        fail(f"wheel METADATA Name is {fields.get('Name')!r}, expected 'binal'")
    if fields.get("Version") != version:
        fail(
            f"wheel METADATA Version is {fields.get('Version')!r}, expected {version!r}"
        )
    requires_python = fields.get("Requires-Python", "")
    if "3.13" not in requires_python:
        fail(f"wheel METADATA Requires-Python is {requires_python!r}, expected >=3.13")
    # Metadata 2.4 expresses the license as License-Expression (PEP 639);
    # older metadata uses License. Accept either spelling.
    license_value = fields.get("License") or fields.get("License-Expression")
    if license_value != "MIT":
        fail(f"wheel METADATA license is {license_value!r}, expected 'MIT'")
    if (
        fields.get("Author-email")
        != "Oceanus <295322314+oceanus403@users.noreply.github.com>"
    ):
        fail(
            f"wheel METADATA Author-email is {fields.get('Author-email')!r}, expected 'Oceanus <295322314+oceanus403@users.noreply.github.com>'"
        )
    if "binal/py.typed" not in wheel_names:
        fail("wheel is missing binal/py.typed")
    if not any(name.startswith("binal/__init__.py") for name in wheel_names):
        fail("wheel is missing binal/__init__.py")

    sdist_name = f"binal-{version}.tar.gz"
    with tarfile.open(dist / sdist_name, "r:gz") as tar:
        sdist_names = tar.getnames()
    prefix = f"binal-{version}/"
    required = {
        f"{prefix}pyproject.toml",
        f"{prefix}README.md",
        f"{prefix}src/binal/__init__.py",
        f"{prefix}src/binal/py.typed",
    }
    missing = required - set(sdist_names)
    if missing:
        fail(f"sdist is missing {sorted(missing)}")

    print(
        f"verify_dist: OK: {wheel_name} and {sdist_name} verified for version {version}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python scripts/verify_dist.py <version>", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1])
