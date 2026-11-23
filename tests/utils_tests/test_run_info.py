"""Tests for run provenance collection (``proto_language.utils.run_info``)."""

import shutil
import subprocess
from pathlib import Path

import proto_tools
import pytest
from proto_tools.tools.tool_registry import ToolRegistry

import proto_language
from proto_language.utils import run_info

_GIT = shutil.which("git")
needs_git = pytest.mark.skipif(_GIT is None, reason="git executable not found")


def _git(repo: Path, *args: str) -> str:
    assert _GIT is not None
    argv = [_GIT, "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args]
    return subprocess.run(argv, capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603 -- fixed git argv


def test_collect_run_info_records_versions_and_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    git_state = {"git_sha": "abc123", "git_dirty": False, "git_unavailable": None}
    monkeypatch.setattr(run_info, "_git_state", lambda package_dir: git_state)

    recorded = run_info.StageTools(tools={"random-nucleotide-sample": "1.0.0"}, recorded=True)
    declared = run_info.declared_stage_tools(["random-nucleotide-sample", "random-nucleotide-sample"])
    info = run_info.collect_run_info([recorded, declared])

    # code_digest summarizes exactly the per-file hashes a checkpoint stores as code_version.
    code = run_info.code_version()
    assert info["proto_language"] == {
        "version": proto_language.__version__,
        **git_state,
        "code_digest": run_info.code_digest(code["proto_language"]),
    }
    assert info["proto_tools"] == {
        "version": proto_tools.__version__,
        **git_state,
        "code_digest": run_info.code_digest(code["proto_tools"]),
    }
    assert info["python"].count(".") == 2
    # The version outputs carry: the versions.yaml entry, plus "+dirty" if the toolkit source changed.
    assert list(info["tools"]) == ["random-nucleotide-sample"], "duplicates collapse"
    declared_version = info["tools"]["random-nucleotide-sample"]
    assert declared_version.split("+")[0] == ToolRegistry.get_version("random-nucleotide-sample"), "later stage wins"
    assert info["tools_by_stage"] == [
        {"recorded": True, "tools": {"random-nucleotide-sample": "1.0.0"}},
        {"recorded": False, "tools": {"random-nucleotide-sample": declared_version}},
    ]


def test_code_digest_changes_with_any_file_and_ignores_order() -> None:
    files = {"a.py": "1111", "b/c.py": "2222"}

    assert run_info.code_digest(files) == run_info.code_digest(dict(reversed(files.items())))
    assert run_info.code_digest(files) != run_info.code_digest({**files, "b/c.py": "3333"})
    assert run_info.code_digest(files) != run_info.code_digest({**files, "d.py": "4444"})


def test_declared_stage_tools_rejects_unknown_tool() -> None:
    with pytest.raises(ValueError, match="Unknown tool"):
        run_info.declared_stage_tools(["not-a-tool"])


@needs_git
def test_git_state_reads_commit_and_dirty_state(tmp_path: Path) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")

    clean = run_info._git_state(package)
    (package / "__init__.py").write_text("x = 1\n")

    assert clean == {"git_sha": _git(tmp_path, "rev-parse", "HEAD"), "git_dirty": False, "git_unavailable": None}
    assert run_info._git_state(package)["git_dirty"] is True


@pytest.mark.parametrize("enclosing_repo", [False, True], ids=["no-repo", "nested-in-other-repo"])
def test_git_state_without_own_checkout_records_why(tmp_path: Path, enclosing_repo: bool) -> None:
    """An installed package has no commit, even inside some other repository."""
    package = tmp_path / "site-packages" / "pkg"
    package.mkdir(parents=True)
    if enclosing_repo:
        if _GIT is None:
            pytest.skip("git executable not found")
        (tmp_path / "README").write_text("")
        _git(tmp_path, "init", "-q")
        _git(tmp_path, "add", "README")
        _git(tmp_path, "commit", "-q", "-m", "init")

    state = run_info._git_state(package)

    assert state["git_sha"] is None
    assert state["git_dirty"] is None
    assert state["git_unavailable"]
