"""Run provenance: which code produced a program's results.

``collect_run_info`` records the proto-language and proto-tools versions and git commits, the
Python version, and the version of every proto-tools toolkit a program calls. ``Program`` writes
it as ``run_info.json`` beside each export and inside each stage checkpoint, and warns on resume
when the code differs from the checkpoint's.

Examples:
    >>> info = collect_run_info(["random-nucleotide-sample"])
    >>> info["tools"]  # {'random-nucleotide-sample': '1.0.0'}
"""

import logging
import platform
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

_GIT_TIMEOUT_S = 10


def _git_state(package_dir: Path) -> dict[str, Any]:
    """Return the commit and dirty state of the git checkout whose root holds ``package_dir``.

    Only a checkout with the package directory at its root counts, so an installed package
    inside some other repository (a virtualenv in a project, say) is not given that repository's
    commit. Git is run with a fixed argument list, never through a shell.

    Args:
        package_dir (Path): The package's source directory (e.g. ``.../proto_language``).

    Returns:
        dict[str, Any]: ``git_sha`` (full commit hash) and ``git_dirty`` (uncommitted changes,
            untracked files included), both None when unavailable, with ``git_unavailable``
            saying why (None when available).
    """
    unavailable = {"git_sha": None, "git_dirty": None}
    git = shutil.which("git")
    if git is None:
        return {**unavailable, "git_unavailable": "git executable not found"}

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603 -- fixed git argv, no shell
            [git, "-C", str(package_dir), *args], capture_output=True, text=True, check=False, timeout=_GIT_TIMEOUT_S
        )

    try:
        toplevel = run("rev-parse", "--show-toplevel")
        if toplevel.returncode != 0:
            reason = toplevel.stderr.strip().splitlines()[0] if toplevel.stderr.strip() else "not a git checkout"
            return {**unavailable, "git_unavailable": reason}
        if Path(toplevel.stdout.strip()).resolve() != package_dir.resolve().parent:
            return {**unavailable, "git_unavailable": "package is not at the root of its git checkout"}
        head, status = run("rev-parse", "HEAD"), run("status", "--porcelain")
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(f"git failed for {package_dir}; recording no commit: {exc}")
        return {**unavailable, "git_unavailable": f"git failed: {exc}"}
    for command, result in (("rev-parse HEAD", head), ("status", status)):
        if result.returncode != 0:
            message = result.stderr.strip() or f"exit code {result.returncode}"
            logger.warning(f"git {command} failed for {package_dir}; recording no commit: {message}")
            return {**unavailable, "git_unavailable": f"git {command} failed: {message}"}
    return {"git_sha": head.stdout.strip(), "git_dirty": bool(status.stdout.strip()), "git_unavailable": None}


def _package_info(package: ModuleType) -> dict[str, Any]:
    """Return a package's ``__version__`` and git state.

    Args:
        package (ModuleType): An imported top-level package.

    Returns:
        dict[str, Any]: ``version`` plus the ``_git_state`` fields.
    """
    assert package.__file__ is not None  # noqa: S101 -- mypy type narrowing
    return {"version": package.__version__, **_git_state(Path(package.__file__).parent)}


def _tool_version(key: str) -> str | None:
    """Return the version a tool stamps on its outputs: ``+dirty`` when its source has changed.

    Args:
        key (str): A ``ToolRegistry`` key.

    Returns:
        str | None: The toolkit version, or None for a toolkit without a ``versions.yaml``.

    Raises:
        ValueError: If ``key`` is not a registered tool.
    """
    from proto_tools.tools.tool_registry import ToolRegistry
    from proto_tools.utils.tool_versions import toolkit_version

    version: str | None = toolkit_version(ToolRegistry.get(key).toolkit_dir)  # functools.cache erases the type
    return version


def collect_run_info(tool_keys: Iterable[str]) -> dict[str, Any]:
    """Collect the code versions behind a run.

    Args:
        tool_keys (Iterable[str]): ``ToolRegistry`` keys the program's components call.

    Returns:
        dict[str, Any]: ``proto_language`` and ``proto_tools`` (each ``version``, ``git_sha``,
            ``git_dirty``, ``git_unavailable``), ``python`` (version string), and ``tools``
            (tool key to the version its outputs carry as ``tool_version``).

    Raises:
        ValueError: If a key is not a registered tool.
    """
    import proto_tools

    import proto_language

    return {
        "proto_language": _package_info(proto_language),
        "proto_tools": _package_info(proto_tools),
        "python": platform.python_version(),
        "tools": {key: _tool_version(key) for key in sorted(set(tool_keys))},
    }
