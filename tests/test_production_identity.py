"""Keep development-repository wiring confined to the files the public release rewrites.

This repository is the private development copy (``proto-bio/proto-language-dev``), and it pins
and installs the private ``proto-bio/proto-tools-dev``. The public ``evo-design/proto-language``
is produced from it by rewriting, by hand, the handful of files that name the private repos (the
submodule URL, the ``proto_tools`` dependency, the CI token steps, and the notes that explain
them). ``_ALLOWED_FILES`` is that handful: it is the checklist of what the public release must
rewrite. Any other tracked file that names a dev repo would ship the private wiring publicly (or
break there), so it fails here instead. Keep the allowlist exact: add a file only when it must
name the dev repos and the release process rewrites it, and delete an entry once the file no
longer needs to.
"""

import subprocess
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TEXT_SUFFIXES = {
    ".bib",
    ".cfg",
    ".ini",
    ".ipynb",
    ".json",
    ".md",
    ".py",
    ".rst",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
_TEXT_NAMES = {".gitmodules"}
_DEV_MARKERS = ("proto-tools-dev", "proto-language-dev", "proto-bio/")

# File -> why it may name the development repositories.
_ALLOWED_FILES = {
    ".gitmodules": "submodule URL of the private proto-tools-dev repo",
    "pyproject.toml": "proto_tools git dependency on proto-tools-dev@main",
    ".github/workflows/checks.yml": "git credential for the private proto_tools dependency",
    ".github/workflows/integration-tests.yml": "git credential for the private proto_tools dependency",
    ".github/workflows/unit-tests.yml": "git credential for the private proto_tools dependency",
    ".github/workflows/submodule-check.yml": "compares the pin against proto-tools-dev@main",
    "notes/dev.md": "documents the private submodule, its CI token, and the submodule check",
    "tests/test_production_identity.py": "defines the markers this test searches for",
}


def _tracked_text_files() -> list[str]:
    """Return repo-relative paths of tracked text files, excluding the proto-tools submodule."""
    listing = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607 — git from PATH, as in any checkout
        cwd=_REPO_ROOT,
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    paths = [p for p in listing.split("\0") if p]
    assert paths, f"git ls-files returned no files under {_REPO_ROOT}"
    return sorted(
        p
        for p in paths
        if (Path(p).suffix in _TEXT_SUFFIXES or Path(p).name in _TEXT_NAMES) and (_REPO_ROOT / p).is_file()
    )


def _files_naming_dev_repos() -> dict[str, list[str]]:
    """Map each tracked text file that names a dev repo to the markers it contains."""
    found = {}
    for rel_path in _tracked_text_files():
        content = (_REPO_ROOT / rel_path).read_text(encoding="utf-8", errors="replace")
        markers = [marker for marker in _DEV_MARKERS if marker in content]
        if markers:
            found[rel_path] = markers
    return found


def test_dev_repo_names_only_in_allowlisted_files() -> None:
    """A dev-repo name outside ``_ALLOWED_FILES`` would leak into, or break, the public release."""
    leaks = {path: markers for path, markers in _files_naming_dev_repos().items() if path not in _ALLOWED_FILES}
    assert not leaks, (
        "Development-repository names found outside the allowlist:\n"
        + "\n".join(f"  {path}: {markers}" for path, markers in sorted(leaks.items()))
        + "\nUse the public name (evo-design/proto-language, evo-design/proto-tools), or, if the file must "
        "name the dev repo and the public release rewrites it, add it to _ALLOWED_FILES with the reason."
    )


def test_allowlist_is_exact() -> None:
    """Every allowlisted file still names a dev repo, so the release checklist does not go stale."""
    stale = sorted(set(_ALLOWED_FILES) - set(_files_naming_dev_repos()))
    assert not stale, f"_ALLOWED_FILES entries that no longer name a dev repo: {stale}. Remove them."
