"""The reported version must be the version that was actually installed.

``tensor_spline.__version__`` used to be a string written by hand. When the
package version in ``pyproject.toml`` moved on and the string did not, the
published 2.0.1 reported itself as 2.0.0. The version now comes from the
installed distribution metadata, and this test makes sure it agrees with
``pyproject.toml`` as well, so a forgotten bump fails the build.
"""

import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import tensor_spline

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def _declared_version() -> str:
    """The version declared in pyproject.toml.

    tomllib only exists on Python 3.11 and later and the test matrix starts
    at 3.10, so the one line is read with a regular expression rather than
    pulling in a TOML parser.
    """
    text = PYPROJECT.read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    assert match is not None, "no version found in pyproject.toml"
    return match.group(1)


def test_the_installed_metadata_matches_pyproject():
    """The installed distribution must be the one pyproject declares."""
    try:
        installed = version("tensor-spline")
    except PackageNotFoundError:  # pragma: no cover - not installed
        import pytest

        pytest.skip("tensor-spline is not installed in this environment")
    assert installed == _declared_version()


def test_the_module_reports_the_installed_version():
    """__version__ must be the installed version, not a literal."""
    try:
        installed = version("tensor-spline")
    except PackageNotFoundError:  # pragma: no cover - not installed
        import pytest

        pytest.skip("tensor-spline is not installed in this environment")
    assert tensor_spline.__version__ == installed


def test_the_version_is_not_a_hardcoded_literal():
    """The version must not be a release number written into the source."""
    import re

    source = Path(tensor_spline.__file__).read_text(encoding="utf-8")
    assert re.search(r'__version__\s*=\s*"\d+\.\d+', source) is None, (
        "the version is a literal in the source; it must come from the "
        "installed distribution metadata"
    )
