"""Run provenance: which code produced a program's results.

``collect_run_info`` records the proto-language and proto-tools versions, git commits, and
source digests, the Python version, and, per program stage, the proto-tools tools that stage
called with their versions; ``Program.export`` writes it as ``run_info.json``. A stage run by
``Program`` records its calls (``ToolRegistry.record_calls``); one that was not (an older
checkpoint) falls back to the tools its components declare, flagged ``recorded: false``.
``code_version`` hashes every source file of both packages; stage checkpoints store it so
resume can name the files that changed.

Examples:
    >>> info = collect_run_info([declared_stage_tools(["random-nucleotide-sample"])])
    >>> info["tools"]  # {'random-nucleotide-sample': '1.0.0'}
"""

import hashlib
import logging
import platform
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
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


def source_files(package_dir: Path) -> dict[str, str]:
    """Short SHA-256 of every ``.py`` file under ``package_dir``, keyed by path relative to it.

    Hashing the files themselves identifies the code whether it is a clean checkout, has
    uncommitted or untracked edits, or is an installed copy.

    Args:
        package_dir (Path): Directory of an imported package.

    Returns:
        dict[str, str]: ``{relative_path: sha256_prefix}``.
    """
    return {
        path.relative_to(package_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        for path in sorted(package_dir.rglob("*.py"))
        if "__pycache__" not in path.parts
    }


def code_version() -> dict[str, dict[str, str]]:
    """The proto-language and proto-tools source files, hashed (see ``source_files``).

    Returns:
        dict[str, dict[str, str]]: ``source_files`` of each package, keyed by package name.
    """
    import proto_tools

    import proto_language

    return {
        "proto_language": source_files(Path(proto_language.__file__).resolve().parent),
        "proto_tools": source_files(Path(proto_tools.__file__).resolve().parent),
    }


def code_digest(files: dict[str, str]) -> str:
    """Reduce ``source_files`` output to one short hash, equal exactly when every file matches.

    Args:
        files (dict[str, str]): ``{relative_path: sha256_prefix}`` from ``source_files``.

    Returns:
        str: 16-hex SHA-256 over the sorted ``path:hash`` lines.
    """
    lines = "".join(f"{path}:{digest}\n" for path, digest in sorted(files.items()))
    return hashlib.sha256(lines.encode()).hexdigest()[:16]


def _package_info(package: ModuleType) -> dict[str, Any]:
    """Return a package's ``__version__``, git state, and source digest.

    Args:
        package (ModuleType): An imported top-level package.

    Returns:
        dict[str, Any]: ``version``, the ``_git_state`` fields, and ``code_digest`` (see
            ``code_digest``), which catches uncommitted edits a git commit cannot.
    """
    assert package.__file__ is not None  # noqa: S101 -- mypy type narrowing
    package_dir = Path(package.__file__).resolve().parent
    return {
        "version": package.__version__,
        **_git_state(package_dir),
        "code_digest": code_digest(source_files(package_dir)),
    }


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


@dataclass(frozen=True)
class StageTools:
    """The tools behind one program stage, with their versions.

    Attributes:
        tools (Mapping[str, str | None]): ``ToolRegistry`` key to the version its outputs carry.
        recorded (bool): True when ``tools`` lists the calls the stage made; False when the stage was
            not recorded and ``tools`` lists what its components declare in ``tools_called``.
    """

    tools: Mapping[str, str | None]
    recorded: bool


def recorded_stage_tools(calls: Mapping[str, str | None]) -> StageTools:
    """Return a stage's tools from the calls ``ToolRegistry.record_calls`` saw.

    Args:
        calls (Mapping[str, str | None]): Tool key to the version recorded when it was called.

    Returns:
        StageTools: The recorded tools.
    """
    return StageTools(tools=dict(calls), recorded=True)


def declared_stage_tools(tool_keys: Iterable[str]) -> StageTools:
    """Return a stage's tools from what its components declare, for a stage with no record.

    Args:
        tool_keys (Iterable[str]): ``ToolRegistry`` keys the stage's components declare.

    Returns:
        StageTools: The declared tools at their current versions.

    Raises:
        ValueError: If a key is not a registered tool.
    """
    return StageTools(tools={key: _tool_version(key) for key in sorted(set(tool_keys))}, recorded=False)


def collect_run_info(stages: Sequence[StageTools]) -> dict[str, Any]:
    """Collect the code versions behind a run.

    Args:
        stages (Sequence[StageTools]): The tools behind each stage, in stage order.

    Returns:
        dict[str, Any]: ``proto_language`` and ``proto_tools`` (each ``version``, ``git_sha``,
            ``git_dirty``, ``git_unavailable``, ``code_digest``), ``python`` (version string), ``tools``
            (every stage's tools, key to version; a later stage's version wins), and ``tools_by_stage``
            (per stage, ``recorded`` and its ``tools``).
    """
    import proto_tools

    import proto_language

    tools: dict[str, str | None] = {}
    for stage in stages:
        tools.update(stage.tools)
    return {
        "proto_language": _package_info(proto_language),
        "proto_tools": _package_info(proto_tools),
        "python": platform.python_version(),
        "tools": dict(sorted(tools.items())),
        "tools_by_stage": [
            {"recorded": stage.recorded, "tools": dict(sorted(stage.tools.items()))} for stage in stages
        ],
    }
