"""Decide whether a change to this repository publishes a new proto-language release.

``RELEASED`` lists what ships in the package, and a change under any of it publishes a release when
it merges to ``main``. ``NOT_RELEASED`` ships too, but a change to it alone waits for the next
release. ``tests/test_pypi_paths.py`` checks both against a built wheel, so
a file shipped from anywhere else fails CI instead of going out unnoticed.

Reads changed paths on stdin, one per line, and prints ``true`` or ``false``. The publish workflow
and the pull request label both run it, so they always agree.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable

RELEASED = ("proto_language/", "pyproject.toml", "LICENSE")
# The PyPI project description. An edit to it alone appears on PyPI with the next release.
NOT_RELEASED = ("README.md",)


def matches(path: str, entries: Iterable[str]) -> bool:
    """Report whether ``path`` is one of ``entries``, or under one that ends in ``/``."""
    return any(path.startswith(entry) if entry.endswith("/") else path == entry for entry in entries)


def releases(paths: Iterable[str]) -> bool:
    """Report whether a change touching ``paths`` publishes a release."""
    return any(matches(path, RELEASED) for path in paths)


def main() -> None:
    """Read changed paths from stdin and print whether they publish a release."""
    paths = [line.strip() for line in sys.stdin if line.strip()]
    sys.stdout.write("true\n" if releases(paths) else "false\n")


if __name__ == "__main__":
    main()
