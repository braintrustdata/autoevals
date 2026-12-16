"""
Nox runs the Python tests against each supported version of the dependencies
autoevals integrates with. A few commands to check out:

    nox                        Run all sessions.
    nox -l                     List all sessions.
    nox -s <session>           Run a specific session.
    nox ... -- -k <pattern>    Pass arguments through to pytest.
"""

import os
import pathlib
import sys
import tempfile

import nox
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


nox.options.default_venv_backend = "uv"

PROJECT_DIR = pathlib.Path(__file__).parent
MATRIX = tomllib.loads((PROJECT_DIR / "pyproject.toml").read_text())["tool"]["autoevals"]["matrix"]
LATEST = "latest"


def _matrix_versions(package: str) -> tuple[str, ...]:
    """Return "latest" (the version in uv.lock), then the versions in [tool.autoevals.matrix.<package>], newest first."""
    return (LATEST, *sorted(MATRIX[package], key=Version, reverse=True))


def _install_locked(session: nox.Session) -> None:
    """Install autoevals in editable mode and every extra at the versions in uv.lock."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        requirements = f.name
    try:
        session.run_install(
            "uv",
            "export",
            "--project",
            str(PROJECT_DIR),
            "--frozen",
            "--all-extras",
            "--no-hashes",
            "--no-emit-project",
            "-o",
            requirements,
            silent=True,
        )
        session.install("-r", requirements, silent=True)
    finally:
        os.unlink(requirements)
    session.install("--no-deps", "-e", ".", silent=True)


def _install_matrix_dep(session: nox.Session, package: str, version: str) -> None:
    if version != LATEST:
        session.install(MATRIX[package][version], silent=True)


OPENAI_VERSIONS = _matrix_versions("openai")


@nox.session
@nox.parametrize("version", OPENAI_VERSIONS, ids=OPENAI_VERSIONS)
def test_openai(session: nox.Session, version: str) -> None:
    """Run the test suite with each supported openai version."""
    _install_locked(session)
    _install_matrix_dep(session, "openai", version)
    session.run("uv", "pip", "check")
    session.run("pytest", *session.posargs)
