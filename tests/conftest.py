"""tests/conftest.py.

Supports the same CLI options and markers as the proto-tools submodule's tests.

Gate flags come in three families, and the name says which:
  --with-*     ALSO run something the suite skips by default
  --only-*     ONLY that kind of test; everything else is skipped
  --no-* / --*-only   SKIP something that runs by default

  --cpu-only        SKIP GPU tests (uses_gpu)
  --gpu-only        SKIP CPU-only tests (uses_cpu without uses_gpu)
  --no-envs         SKIP tests that build or run a tool env (uses_env)
  --with-slow       ALSO run slow tests
  --only-slow       ONLY slow tests
  --with-network    ALSO run tests that call a live external service (network)
  --with-ext        ALSO run extensive combinatorial tests (extensive); implies --with-slow
                    (long form: --with-extensive)
  --multi-gpu       ONLY tests needing two or more GPUs (uses_gpu(n), n >= 2); runs slow ones too
  --skip-ci         SKIP tests marked skip_ci (mimics CI)
  --no-log-console  Disable console logging during tests
  --random-order    Shuffle test order (this suite is deterministic by default)
"""

import functools
import json
import logging
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from proto_language import setup_logging


# Fixture to patch GeneratorRegistry for mock generators
@pytest.fixture(autouse=True)
def mock_generator_registry(monkeypatch):
    """Patch GeneratorRegistry to return autoregressive category for mock generators."""
    from proto_language.generator import generator_registry

    original_get_key = generator_registry.GeneratorRegistry.get_key

    # Map mock generators to real registry keys so they pass compatible_generators checks.
    # Autoregressive mocks → "evo1", mutation → "random-protein", inverse_folding → "proteinmpnn".
    _MOCK_KEY_MAP = {
        "MockAutoregressiveGenerator": "evo1",
        "MockAutoregressiveGeneratorNoKVCache": "evo1",
        "ControlledMockGenerator": "evo1",
        "SegmentAwareMockGenerator": "evo1",
        "AccumulativeTrackingGenerator": "evo1",
        "TrackingKVCacheGenerator": "evo1",
        "MockMutationGenerator": "random-protein",
        "MockCyclingGenerator": "random-protein",
        "MockInverseFoldingGenerator": "proteinmpnn",
    }

    original_find_key = generator_registry.GeneratorRegistry.find_key

    def patched_key_lookup(generator):
        key = _MOCK_KEY_MAP.get(generator.__class__.__name__)
        return key if key is not None else original_get_key(generator)

    def patched_find_key(generator):
        key = _MOCK_KEY_MAP.get(generator.__class__.__name__)
        return key if key is not None else original_find_key(generator)

    monkeypatch.setattr(
        generator_registry.GeneratorRegistry,
        "get_key",
        classmethod(lambda cls, gen: patched_key_lookup(gen)),
    )
    monkeypatch.setattr(
        generator_registry.GeneratorRegistry,
        "find_key",
        classmethod(lambda cls, gen: patched_find_key(gen)),
    )


def pytest_addoption(parser):
    """Add custom command line options to pytest."""
    parser.addoption(
        "--cpu-only",
        action="store_true",
        default=False,
        help="Run only CPU tests, skip GPU tests",
    )
    parser.addoption(
        "--gpu-only",
        action="store_true",
        default=False,
        help="Run only GPU tests, skip CPU tests",
    )
    parser.addoption(
        "--multi-gpu",
        action="store_true",
        default=False,
        help="Run only tests that need two or more GPUs (uses_gpu(n), n >= 2), including slow ones",
    )
    parser.addoption(
        "--with-slow",
        action="store_true",
        default=False,
        help="ALSO run slow tests, which are skipped by default",
    )
    parser.addoption(
        "--only-slow",
        action="store_true",
        default=False,
        help="ONLY slow tests; everything else is skipped",
    )
    parser.addoption(
        "--with-network",
        action="store_true",
        default=False,
        help="ALSO run tests that call live external services (marked network), which are skipped "
        "by default. This does not narrow the run: everything else still runs too. For ONLY the "
        "network tests, add -m network. Not enabled by --with-slow.",
    )
    parser.addoption(
        "--skip-ci",
        action="store_true",
        default=False,
        help="Skip tests marked with skip_ci (mimics CI environment behavior)",
    )
    parser.addoption(
        "--no-envs",
        action="store_true",
        default=False,
        help="Skip tests that build or run a tool env (marked uses_env, which every uses_gpu test is too).",
    )
    parser.addoption(
        "--with-extensive",
        "--with-ext",
        action="store_true",
        default=False,
        dest="extensive",
        help="ALSO run extensive combinatorial tests (marked extensive), e.g. every optimizer x "
        "generator combination. Implies --with-slow.",
    )
    parser.addoption(
        "--no-log-console",
        action="store_true",
        default=False,
        help="Disable console logging during tests",
    )
    parser.addoption(
        "--random-order",
        action="store_true",
        default=False,
        help="Shuffle test order (pytest-randomly's reordering, which this suite disables by default)",
    )


def pytest_configure(config):
    """Configure pytest with custom markers and options."""
    # Set environment variable to indicate we're in pytest
    # This prevents setup_logging() from creating timestamped files during test imports
    os.environ["PYTEST_RUNNING"] = "1"

    # Hide CUDA devices when --skip-ci is specified to simulate CI environment
    if config.getoption("--skip-ci"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    # Deterministic order by default, so a failure reproduces from the same command that found it.
    # Integration CI passes --random-order, which is where order-dependence is worth surfacing.
    if hasattr(config.option, "randomly_reorganize"):
        config.option.randomly_reorganize = bool(config.getoption("--random-order"))

    # Note: We don't configure pytest's log file here. Instead, we rely on
    # setup_logging() in the setup_test_logging fixture which already has
    # the ProtoLanguageOnlyFilter applied


def pytest_runtest_logstart(nodeid, location):
    """Log when a test starts (DEBUG level, file only)."""
    logger = logging.getLogger("proto_language.tests")
    logger.debug(f"TEST START: {nodeid}")


def pytest_runtest_logreport(report):
    """Log test results (DEBUG level to avoid console output)."""
    logger = logging.getLogger("proto_language.tests")

    # Only log on the call phase (not setup/teardown)
    if report.when == "call":
        if report.passed:
            logger.debug(f"TEST PASSED: {report.nodeid}")
        elif report.failed:
            logger.error(f"TEST FAILED: {report.nodeid}")
            if report.longrepr:
                # Use DEBUG level to keep it file-only, but prefix with ERROR for visibility in logs
                logger.debug(f"Error Traceback:\n{report.longreprtext}")


def pytest_sessionfinish(session, exitstatus):
    """Log test session summary at the end."""
    logger = logging.getLogger("proto_language.tests")

    # Get test statistics from the session
    test_reports = session.items
    num_collected = len(test_reports)

    # Count passed and failed tests from the terminal reporter
    if hasattr(session.config, "pluginmanager"):
        terminalreporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if terminalreporter:
            stats = terminalreporter.stats

            passed = len(stats.get("passed", []))
            failed = len(stats.get("failed", []))
            skipped = len(stats.get("skipped", []))
            errors = len(stats.get("error", []))

            # Build summary message
            summary_lines = [
                "\n" + "=" * 80,
                "TEST SESSION SUMMARY",
                "=" * 80,
                f"Tests collected: {num_collected}",
                f"Tests passed:    {passed}",
                f"Tests failed:    {failed}",
                f"Tests skipped:   {skipped}",
                f"Tests errors:    {errors}",
            ]

            # Add list of failed tests if any
            if failed > 0:
                summary_lines.append("\nFailed tests:")
                failed_reports = stats.get("failed", [])
                summary_lines.extend(f"  - {report.nodeid}" for report in failed_reports)

            # Add list of error tests if any
            if errors > 0:
                summary_lines.append("\nTests with errors:")
                error_reports = stats.get("error", [])
                summary_lines.extend(f"  - {report.nodeid}" for report in error_reports)

            summary_lines.append("=" * 80)

            # Log the summary at INFO level so it appears in both console and file
            summary_message = "\n".join(summary_lines)
            logger.info(summary_message)


def _required_gpus(item: pytest.Item) -> int:
    """GPUs a test needs: the largest ``uses_gpu(n)`` count (1 for bare ``uses_gpu``, 0 if unmarked)."""
    return max((marker.args[0] if marker.args else 1 for marker in item.iter_markers("uses_gpu")), default=0)


@functools.cache
def _declared_credentials() -> frozenset[str]:
    """Environment variables that a proto-tools ``ConfigField(credential=...)`` somewhere falls back to."""
    from proto_tools.tools.tool_registry import ToolRegistry

    declared = set()
    for spec in ToolRegistry.list_all():
        model = spec.config_model
        for name in model.credential_fields() if hasattr(model, "credential_fields") else ():
            extra = model.model_fields[name].json_schema_extra
            if isinstance(extra, dict) and extra.get("credential"):
                declared.add(extra["credential"])
    return frozenset(declared)


def _skip_without_credentials(items) -> None:
    """Skip ``requires_credential(...)`` tests, at collection, unless every named credential is set.

    The names must be credentials some proto-tools config declares, so a typo fails the run rather
    than quietly skipping the test forever. A blank value counts as unset, as it does for the config.
    """
    for item in items:
        marker = item.get_closest_marker("requires_credential")
        if marker is None:
            continue
        unknown = [name for name in marker.args if name not in _declared_credentials()]
        if not marker.args or unknown:
            raise pytest.UsageError(
                f"{item.nodeid}: requires_credential({', '.join(map(repr, marker.args))}) must name credentials "
                f"declared by a ConfigField(credential=...); unknown: {unknown or 'none given'}. "
                f"Known: {', '.join(sorted(_declared_credentials()))}"
            )
        missing = [name for name in marker.args if not os.environ.get(name, "").strip()]
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"needs credential {' and '.join(missing)} set in the environment"))


def pytest_collection_modifyitems(config, items):
    """Modify test collection based on command line options and auto-mark tests."""
    _skip_without_credentials(items)
    # --multi-gpu: keep only tests that need two or more GPUs. uses_gpu(n) is the source of truth;
    # pytest's -m cannot select on a marker's positional argument.
    multi_gpu = config.getoption("--multi-gpu")
    if multi_gpu:
        single = [item for item in items if _required_gpus(item) < 2]
        if single:
            items[:] = [item for item in items if _required_gpus(item) >= 2]
            config.hook.pytest_deselected(items=single)

    # Auto-mark CPU tests — skip if already tagged (uses_gpu or explicit uses_cpu(n))
    # so we don't stack a zero-arg duplicate on top of an explicit count.
    # A GPU test always runs a tool env, so it is marked uses_env too.
    for item in items:
        markers = list(item.iter_markers())
        if not any(m.name == "uses_gpu" for m in markers) and not any(m.name == "uses_cpu" for m in markers):
            item.add_marker(pytest.mark.uses_cpu)
        if any(m.name == "uses_gpu" for m in markers) and not any(m.name == "uses_env" for m in markers):
            item.add_marker(pytest.mark.uses_env)

    # Skip tests marked with skip_ci when running in GitHub Actions or --skip-ci is specified
    if os.getenv("GITHUB_ACTIONS") == "true" or config.getoption("--skip-ci"):
        skip_ci = pytest.mark.skip(reason="Skipped in CI environment (GitHub Actions or --skip-ci)")
        for item in items:
            if "skip_ci" in item.keywords:
                item.add_marker(skip_ci)

    # Skip GPU tests when --cpu-only is specified
    if config.getoption("--cpu-only"):
        skip_gpu = pytest.mark.skip(reason="--cpu-only specified")
        for item in items:
            if "uses_gpu" in item.keywords:
                item.add_marker(skip_gpu)

    # Skip CPU tests when --gpu-only is specified
    elif config.getoption("--gpu-only"):
        skip_cpu = pytest.mark.skip(reason="--gpu-only specified")
        for item in items:
            if "uses_cpu" in item.keywords and "uses_gpu" not in item.keywords:
                item.add_marker(skip_cpu)

    # Handle slow test filtering
    # Multi-GPU tests are mostly slow; --multi-gpu runs them all rather than selecting and then skipping them.
    run_slow = config.getoption("--with-slow") or multi_gpu
    run_slow_only = config.getoption("--only-slow")

    if run_slow_only:
        skip_non_slow = pytest.mark.skip(reason="--only-slow specified, skipping non-slow tests")
        for item in items:
            if "slow" not in item.keywords:
                item.add_marker(skip_non_slow)
    elif not run_slow and not config.getoption("extensive"):
        skip_slow = pytest.mark.skip(reason="slow test (use --with-slow to add them, or --only-slow to run only them)")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)

    # Skip tests that build or run a tool env when --no-envs is specified
    if config.getoption("--no-envs"):
        skip_env = pytest.mark.skip(reason="builds or runs a tool env; --no-envs specified")
        for item in items:
            if "uses_env" in item.keywords:
                item.add_marker(skip_env)

    # Skip tests that call live external services unless --with-network is specified. --with-slow
    # does not enable them: an upstream queue or outage would otherwise decide how long a run takes.
    if not config.getoption("--with-network"):
        skip_network = pytest.mark.skip(reason="needs network access to an external service; pass --with-network")
        for item in items:
            if "network" in item.keywords:
                item.add_marker(skip_network)

    # Skip extensive tests unless --with-ext (or --with-extensive) is specified
    if not config.getoption("extensive"):
        skip_extensive = pytest.mark.skip(reason="extensive test (use --with-ext to run)")
        for item in items:
            if "extensive" in item.keywords:
                item.add_marker(skip_extensive)

    # Validate uses_gpu(kind=...) spellings against proto-tools' ACCELERATOR_KINDS, so both layers
    # agree on what a kind is. Deliberately outside the device-count block below: that block is
    # skipped under --cpu-only, which is what CI runs, so a typo checked only there would stay
    # green in CI and surface weeks later on whoever next ran the GPU suite.
    # proto-tools has a shared unknown_accelerator_kinds() helper for this; it is not in the
    # pinned commit yet, so the membership test is spelled out here until a later pin bump.
    from proto_tools.utils.device import ACCELERATOR_KINDS

    for item in items:
        for marker in item.iter_markers("uses_gpu"):
            kind = marker.kwargs.get("kind")
            if kind is not None and kind not in ACCELERATOR_KINDS:
                raise pytest.UsageError(
                    f"{item.nodeid}: uses_gpu(kind=...) must be one of {ACCELERATOR_KINDS}, not {kind!r}"
                )

    # Skip uses_gpu(n, kind=...) tests when too few accelerators are visible. Bare uses_gpu
    # means one device of any kind; kind= narrows it to that kind. Counting is per accelerator
    # kind, matching proto-tools: a test needs n devices of ONE kind, not n devices in total.
    # Helpers come from proto-tools (shared runtime), so both layers count identically.
    # Skipped under --cpu-only — the --cpu-only block above already skip-marks every uses_gpu
    # test, and the probes shell out to nvidia-smi, which we shouldn't pay for on CPU runs.
    if not config.getoption("--cpu-only"):
        from proto_tools.utils.device import visible_gpus

        per_kind = {kind: len(visible_gpus(kind)) for kind in ACCELERATOR_KINDS}
        for item in items:
            for marker in item.iter_markers("uses_gpu"):
                required = marker.args[0] if marker.args else 1
                kind = marker.kwargs.get("kind")
                kinds = (kind,) if kind else ACCELERATOR_KINDS
                available = max((per_kind[k] for k in kinds), default=0)
                if available < required:
                    unit = "GPU" if required == 1 else "GPUs"
                    of_kind = f" of kind {kind!r}" if kind else " of one kind"
                    item.add_marker(
                        pytest.mark.skip(reason=f"Requires {required} {unit}{of_kind}, only {available} visible")
                    )

    # Skip uses_cpu(n) tests when fewer than n CPUs are visible. Bare uses_cpu = count=1.
    # _detect_cpus has no subprocess cost — fine to run unconditionally.
    from proto_tools.utils.tool_pool import _detect_cpus

    visible_cpus = _detect_cpus()
    for item in items:
        for marker in item.iter_markers("uses_cpu"):
            required = marker.args[0] if marker.args else 1
            if visible_cpus < required:
                unit = "CPU" if required == 1 else "CPUs"
                item.add_marker(pytest.mark.skip(reason=f"Requires {required} {unit}, only {visible_cpus} visible"))


@pytest.fixture(scope="session", autouse=True)
def setup_test_logging(request):
    """Set up logging for the test session. Runs early to prevent timestamped log files."""
    # Use same log directory as application logs (logs/ in project root)
    project_root = Path(__file__).parent.parent
    log_dir = str(project_root / "logs")

    # Get options from command line
    no_log_console = request.config.getoption("--no-log-console")
    k_expression = request.config.getoption("-k", default=None)

    # Clear any existing handlers first to prevent duplicate log files
    bio_prog_logger = logging.getLogger("proto_language")
    bio_prog_logger.handlers.clear()

    # Create header with pytest command and timestamp
    pytest_command = " ".join(sys.argv)
    now = datetime.now()
    timestamp = now.strftime("%H:%M:%S")
    datestamp = now.strftime("%m/%d/%Y")
    header = f"Pytest Run Command: `{pytest_command}`\nRun Started: {timestamp} on {datestamp}\n{'=' * 80}\n\n"

    # Create log filename based on -k parameter or timestamp
    if k_expression:
        # Sanitize the -k expression to make it filename-safe
        # Replace spaces with underscores, remove special characters
        sanitized = re.sub(r"[^\w\s-]", "", k_expression)  # Remove special chars except spaces, hyphens, underscores
        sanitized = re.sub(r"\s+", "_", sanitized)  # Replace spaces with underscores
        sanitized = sanitized.strip("_")  # Remove leading/trailing underscores
        log_filename = f"pytest_{sanitized}.log"
    else:
        # Use timestamp for the log file
        file_timestamp = now.strftime("%Y%m%d_%H%M%S")
        log_filename = f"pytest_{file_timestamp}.log"

    # Configure logging (use pytest's --log-cli-level for level control)
    setup_logging(
        level=logging.INFO,
        log_dir=log_dir,
        log_filename=log_filename,
        log_to_file=True,
        log_to_console=not no_log_console,
        log_file_header=header,
    )

    # Suppress noisy third-party loggers that aren't suppressed by setup_logging
    # (setup_logging only suppresses proto_language's child loggers)
    noisy_test_loggers = [
        "httpcore",
        "httpx",
        "asyncio",
        "urllib3",
    ]
    for logger_name in noisy_test_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    yield


@pytest.fixture(autouse=True)
def _no_env_builds(request, monkeypatch):
    """Under ``--no-envs``, fail any test that reaches a tool env.

    ``--no-envs`` skips ``uses_env`` tests; an unmarked test that still calls a real tool would
    otherwise build (or start) that tool's env silently, which CI's unit run must never do.
    ``ToolInstance._ensure_env`` is the step every env-backed dispatch, run, and ``ensure_ready``
    goes through before it builds or starts an env, so it raises here instead. Mock the tool, or
    mark the test ``uses_env``.
    """
    if not request.config.getoption("--no-envs"):
        return
    from proto_tools.utils.tool_instance import ToolInstance

    def _refuse_env(self: ToolInstance) -> None:
        raise RuntimeError(
            f"{request.node.nodeid} reached the {self.toolkit!r} tool env under --no-envs; "
            "mock the tool call or mark the test uses_env"
        )

    monkeypatch.setattr(ToolInstance, "_ensure_env", _refuse_env)


@pytest.fixture(autouse=True)
def _default_raise_mode(monkeypatch):
    """Run every test in proto-tools' default raise mode.

    If ``PROTO_CAPTURE_ERRORS`` leaks in from the shell or CI, tool wrappers return
    ``success=False`` outputs instead of raising, and a test asserting the error a tool raises
    sees a different one (or none) instead. A test that needs capture mode sets it with
    ``monkeypatch.setenv("PROTO_CAPTURE_ERRORS", "1")``.
    """
    monkeypatch.delenv("PROTO_CAPTURE_ERRORS", raising=False)


# Sample PDB content for testing (minimal valid structure)
SAMPLE_PDB_CONTENT = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.246   2.390   0.000  1.00  0.00           O
ATOM      5  N   GLY A   2       3.326   1.562   0.000  1.00  0.00           N
ATOM      6  CA  GLY A   2       3.941   2.877   0.000  1.00  0.00           C
ATOM      7  C   GLY A   2       5.449   2.831   0.000  1.00  0.00           C
ATOM      8  O   GLY A   2       6.074   1.772   0.000  1.00  0.00           O
ATOM      9  N   SER A   3       6.032   4.027   0.000  1.00  0.00           N
ATOM     10  CA  SER A   3       7.476   4.180   0.000  1.00  0.00           C
ATOM     11  C   SER A   3       8.064   5.572   0.000  1.00  0.00           C
ATOM     12  O   SER A   3       7.337   6.562   0.000  1.00  0.00           O
ATOM     13  OG  SER A   3       7.929   3.453   1.135  1.00  0.00           O
ATOM     14  N   VAL A   4       9.377   5.660   0.000  1.00  0.00           N
ATOM     15  CA  VAL A   4      10.044   6.955   0.000  1.00  0.00           C
ATOM     16  C   VAL A   4      11.548   6.820   0.000  1.00  0.00           C
ATOM     17  O   VAL A   4      12.101   5.720   0.000  1.00  0.00           O
ATOM     18  CB  VAL A   4       9.566   7.867  -1.140  1.00  0.00           C
ATOM     19  CG1 VAL A   4      10.238   9.235  -1.043  1.00  0.00           C
ATOM     20  CG2 VAL A   4       8.050   8.008  -1.071  1.00  0.00           C
ATOM     21  N   LEU A   5      12.207   7.978   0.000  1.00  0.00           N
ATOM     22  CA  LEU A   5      13.655   8.068   0.000  1.00  0.00           C
ATOM     23  C   LEU A   5      14.195   9.485   0.000  1.00  0.00           C
ATOM     24  O   LEU A   5      13.424  10.440   0.000  1.00  0.00           O
ATOM     25  CB  LEU A   5      14.232   7.264  -1.171  1.00  0.00           C
ATOM     26  CG  LEU A   5      13.781   7.730  -2.561  1.00  0.00           C
ATOM     27  CD1 LEU A   5      14.329   6.786  -3.630  1.00  0.00           C
ATOM     28  CD2 LEU A   5      14.248   9.152  -2.857  1.00  0.00           C
END
"""


@pytest.fixture
def sample_pdb_content():
    """Return sample PDB content string for tests that need it directly."""
    return SAMPLE_PDB_CONTENT


@pytest.fixture
def temp_pdb_file():
    """Create a temporary PDB file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as f:
        f.write(SAMPLE_PDB_CONTENT)
        temp_path = f.name
    yield temp_path
    if os.path.exists(temp_path):
        os.remove(temp_path)


@pytest.fixture(scope="session")
def toy_json():
    with open(os.path.join(os.path.dirname(__file__), "../examples/jsons/toy.json")) as f:
        return json.load(f)
