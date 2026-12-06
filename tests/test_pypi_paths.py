"""The list of shipped paths in ``scripts/pypi_paths.py`` must cover everything the package ships.

That list decides whether a merge publishes a release, and the pull request label reports the same
decision in advance. A file shipped from a path the list does not name would change the package
without a release, so every file in a built wheel has to map back to it.
"""

import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

from scripts.pypi_paths import NOT_RELEASED, RELEASED, matches, releases

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LISTED = RELEASED + NOT_RELEASED


@pytest.fixture(scope="module")
def wheel_contents(tmp_path_factory: pytest.TempPathFactory) -> set[str]:
    """Build the wheel once and return the names it contains."""
    out = tmp_path_factory.mktemp("wheel")
    result = subprocess.run(  # noqa: S603 — fixed argv: this interpreter and the repo root
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", str(out), str(_REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(f"wheel build failed ({result.returncode}):\n{result.stdout[-1500:]}\n{result.stderr[-1500:]}")
    return set(zipfile.ZipFile(next(out.glob("*.whl"))).namelist())


def test_every_file_in_the_wheel_comes_from_a_listed_path(wheel_contents: set[str]) -> None:
    """A new top-level package or data file outside the list must be added to it, or excluded."""
    unlisted = []
    for name in sorted(wheel_contents):
        top, _, rest = name.partition("/")
        if top.endswith(".dist-info"):
            # Generated metadata, apart from the license files copied in from the repository.
            if rest.startswith("licenses/") and not matches(rest.removeprefix("licenses/"), _LISTED):
                unlisted.append(name)
            continue
        if not matches(name, _LISTED):
            unlisted.append(name)
    assert not unlisted, f"the wheel ships files scripts/pypi_paths.py does not list: {unlisted}"


def test_the_project_readme_is_listed() -> None:
    """The readme becomes the PyPI description, so it ships even though it is not in the wheel's tree."""
    readme = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())["project"]["readme"]
    assert matches(readme, _LISTED)


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["proto_language/core/program.py"], True),
        (["pyproject.toml"], True),
        (["LICENSE"], True),
        (["README.md"], False),
        (["notes/dev.md", "tests/conftest.py", ".github/workflows/unit-tests.yml", "proto-tools"], False),
        (["README.md", "proto_language/__init__.py"], True),
        ([], False),
    ],
    ids=["code", "pyproject", "license", "readme-only", "repo-only", "readme-and-code", "empty"],
)
def test_which_changes_publish(paths: list[str], expected: bool) -> None:
    """Only a change to something that ships publishes a release."""
    assert releases(paths) is expected


def test_a_directory_entry_only_matches_paths_inside_it() -> None:
    """``proto_language/`` must not match a sibling path that merely shares the prefix."""
    assert not matches("proto_language_extra/module.py", ("proto_language/",))
    assert not matches("pyproject.toml.bak", ("pyproject.toml",))
