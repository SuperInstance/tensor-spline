"""The optional extras must fail with a clear message, not a bare ImportError.

The core package depends on torch alone. numpy and scipy live in the ``nd``
extra and matplotlib in the ``plot`` extra. When an optional dependency is
missing, the error must say which extra to install.

The blocker below has to use ``find_spec``: ``find_module`` was removed from
the finder protocol in Python 3.12, so a blocker that only defines it lets
numpy straight through and the check proves nothing.
"""

import subprocess
import sys
import textwrap

BLOCKER = textwrap.dedent(
    """
    import sys

    class Blocker:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in ("numpy", "scipy"):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, Blocker())
    """
)


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", BLOCKER + code],
        capture_output=True,
        text=True,
    )


def test_the_blocker_actually_blocks():
    """The blocker must block, or every check below is meaningless."""
    result = _run("import numpy")
    assert result.returncode != 0, "the blocker did not block numpy"
    assert "No module named" in result.stderr, result.stderr


def test_the_core_imports_without_numpy_or_scipy():
    """The core package must not need the optional dependencies."""
    result = _run("import tensor_spline, torch; print(tensor_spline.__version__)")
    assert result.returncode == 0, result.stderr
    assert "2.0" in result.stdout


def test_the_nd_extra_says_which_extra_to_install():
    """Importing the nd module without numpy must name the extra."""
    result = _run("import tensor_spline.spline_nd")
    assert result.returncode != 0, "the nd module imported without numpy"
    assert "tensor-spline[nd]" in result.stderr, result.stderr


def test_plot_surface_says_which_extra_to_install():
    """The plot helper must name the extra when matplotlib is missing."""
    code = (
        "import torch\n"
        "from tensor_spline import SplineLinear\n"
        "SplineLinear(8, 8, n_control_points=4).plot_surface()\n"
    )
    result = _run(code)
    assert result.returncode != 0, "plot_surface ran without matplotlib"
    assert "tensor-spline[plot]" in result.stderr, result.stderr
