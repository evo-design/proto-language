"""Keep development-repository names out of the public repository.

This is the public ``evo-design/proto-language``. It pins and installs the public
``evo-design/proto-tools``. It is synced from a private development copy whose submodule URL,
``proto_tools`` dependency, CI token steps, and dev notes name the private repos; the sync
rewrites those files to the public names. ``_ALLOWED_FILES`` therefore holds only this test,
which must name the markers it searches for. Any other tracked file that names a dev repo
would point public users at a private repo, so it fails here.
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
