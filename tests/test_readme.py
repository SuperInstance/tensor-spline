"""Every Python example in the README must actually run.

A README that drifts from the code is worse than no README, so the examples
are executed here rather than trusted. The blocks are run in the order they
appear in the file, in one shared namespace, exactly the way a reader works
through the page from the top.

The blocks that draw a figure need matplotlib, which is in the ``dev``
extra, so this test runs in CI without a skip. If matplotlib is genuinely
absent the test says so instead of quietly passing.
"""

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parent.parent / "README.md"


def _python_blocks(text: str):
    """Return every fenced ```python block, with its line number."""
    pattern = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
    return [(text[: match.start()].count("\n") + 1, match.group(1))
            for match in pattern.finditer(text)]


def test_readme_has_examples():
    """The README must still contain the examples this test runs."""
    blocks = _python_blocks(README.read_text(encoding="utf-8"))
    assert len(blocks) >= 7, f"expected the README to keep its examples, found {len(blocks)}"


def test_readme_examples_run():
    """Execute every README example in order, in one namespace."""
    pytest.importorskip("matplotlib", reason="the README draws a figure")

    import matplotlib

    matplotlib.use("Agg")

    blocks = _python_blocks(README.read_text(encoding="utf-8"))
    namespace: dict = {"__name__": "__readme__"}

    for lineno, block in blocks:
        try:
            exec(compile(block, f"README.md:{lineno}", "exec"), namespace)
        except Exception as exc:  # pragma: no cover - only on a broken README
            raise AssertionError(
                f"the README example at line {lineno} failed: {type(exc).__name__}: {exc}\n"
                f"--- block ---\n{block}"
            ) from exc

    assert namespace, "the README examples produced nothing"
