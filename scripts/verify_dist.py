"""Verify the distributions a release publishes.

Usage: python scripts/verify_dist.py <version>

Checks:
- dist/ contains exactly one sdist and one abi3 wheel for each platform
  the release supports, all for the given version (nothing else, so
  stray files can never ship).
- Each wheel's METADATA agrees with the version and declares the
  expected Python requirement, license, and author.
- Each wheel contains the package, its py.typed marker, the native
  extension built for its platform, and the extension's type stub.
- The sdist contains the package sources, the Rust crates, and the
  project files needed to build it.
"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path

# (platform tag prefix, architecture) -> the native extension's file in
# that wheel. Tags carry minimum OS versions (manylinux_2_17_x86_64,
# macosx_11_0_arm64) that the build chooses; only OS and architecture
# are pinned here.
PLATFORMS = {
    ("manylinux", "x86_64"): "binal/_native.abi3.so",
    ("manylinux", "aarch64"): "binal/_native.abi3.so",
    ("macosx", "arm64"): "binal/_native.abi3.so",
    ("macosx", "x86_64"): "binal/_native.abi3.so",
    ("win", "amd64"): "binal/_native.pyd",
}


def platform_of(tag: str) -> tuple[str, str] | None:
    """The (OS, architecture) a wheel's platform tag names; a compressed
    tag set (``a.b``) must name one platform."""
    found = {
        (os_, arch)
        for one in tag.split(".")
        for os_, arch in PLATFORMS
        if one.startswith(os_ + "_") and one.endswith("_" + arch)
    }
    return found.pop() if len(found) == 1 else None


def fail(message: str) -> None:
    print(f"verify_dist: FAIL: {message}", file=sys.stderr)
    sys.exit(1)


def check_wheel(path: Path, version: str, extension: str) -> None:
    wheel = zipfile.ZipFile(path)
    wheel_names = wheel.namelist()
    dist_info = f"binal-{version}.dist-info"
    metadata = wheel.read(f"{dist_info}/METADATA").decode("utf-8")
    fields: dict[str, str] = {}
    for line in metadata.splitlines():
        if ": " in line:
            key, value = line.split(": ", 1)
            fields.setdefault(key, value)
    name = path.name
    if fields.get("Name") != "binal":
        fail(f"{name}: METADATA Name is {fields.get('Name')!r}, expected 'binal'")
    if fields.get("Version") != version:
        fail(
            f"{name}: METADATA Version is {fields.get('Version')!r}, expected {version!r}"
        )
    requires_python = fields.get("Requires-Python", "")
    if "3.13" not in requires_python:
        fail(
            f"{name}: METADATA Requires-Python is {requires_python!r}, expected >=3.13"
        )
    # Metadata 2.4 expresses the license as License-Expression (PEP 639);
    # older metadata uses License. Accept either spelling.
    license_value = fields.get("License") or fields.get("License-Expression")
    if license_value != "MIT":
        fail(f"{name}: METADATA license is {license_value!r}, expected 'MIT'")
    author = "Oceanus <295322314+oceanus403@users.noreply.github.com>"
    if fields.get("Author-email") != author:
        fail(
            f"{name}: METADATA Author-email is {fields.get('Author-email')!r}, expected {author!r}"
        )
    for required in (
        "binal/__init__.py",
        "binal/py.typed",
        "binal/_native.pyi",
        extension,
    ):
        if required not in wheel_names:
            fail(f"{name} is missing {required}")


def main(version: str) -> None:
    dist = Path("dist")
    sdist_name = f"binal-{version}.tar.gz"
    files = {path.name for path in dist.iterdir() if path.is_file()}
    # uv build writes a `.gitignore` containing `*` into dist/; that is the
    # only extra file allowed. Anything else is a stray file that must never
    # ship (the v0.1.1 release carried a stray `default.gitignore`).
    files.discard(".gitignore")
    if sdist_name not in files:
        fail(f"dist/ has no {sdist_name}, found {sorted(files)}")
    wheels = sorted(files - {sdist_name})
    prefix = f"binal-{version}-cp313-abi3-"
    for wheel_name in wheels:
        if not (wheel_name.startswith(prefix) and wheel_name.endswith(".whl")):
            fail(f"dist/ has a stray file {wheel_name!r}")
    for platform, extension in PLATFORMS.items():
        matching = [
            w
            for w in wheels
            if platform_of(w.removeprefix(prefix).removesuffix(".whl")) == platform
        ]
        if len(matching) != 1:
            fail(
                f"dist/ needs exactly one {'-'.join(platform)} wheel, found {matching}"
            )
        check_wheel(dist / matching[0], version, extension)
    if len(wheels) != len(PLATFORMS):
        fail(f"dist/ has {len(wheels)} wheels, expected {len(PLATFORMS)}: {wheels}")

    sdist_name = f"binal-{version}.tar.gz"
    with tarfile.open(dist / sdist_name, "r:gz") as tar:
        sdist_names = tar.getnames()
    prefix = f"binal-{version}/"
    required = {
        f"{prefix}pyproject.toml",
        f"{prefix}Cargo.toml",
        f"{prefix}Cargo.lock",
        f"{prefix}crates/binal-core/src/lib.rs",
        f"{prefix}crates/binal-python/src/lib.rs",
        f"{prefix}README.md",
        f"{prefix}src/binal/__init__.py",
        f"{prefix}src/binal/py.typed",
    }
    missing = required - set(sdist_names)
    if missing:
        fail(f"sdist is missing {sorted(missing)}")

    print(
        f"verify_dist: OK: {sdist_name} and {len(wheels)} wheels verified for version {version}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python scripts/verify_dist.py <version>", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1])
