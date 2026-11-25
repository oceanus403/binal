from importlib.metadata import version

import binal


def test_package_imports() -> None:
    # The version is declared once, in pyproject.toml; __version__ must
    # agree with the installed distribution metadata.
    assert binal.__version__ == version("binal")
