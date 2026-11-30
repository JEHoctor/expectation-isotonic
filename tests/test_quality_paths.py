"""Tests for the CI quality gate's changed-path selection."""

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".forgejo/scripts/quality-required.sh"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("README.md", "false"),
        ("docs/guide.md", "false"),
        ("src/example.py", "true"),
        ("dev/example.py", "true"),
        ("tests/example.py", "true"),
        ("notebooks/example.ipynb", "true"),
        (".forgejo/workflows/quality.yaml", "true"),
        (".forgejo/scripts/quality-required.sh", "true"),
        ("uv.lock", "true"),
        ("pyproject.toml", "true"),
        (".python-version", "true"),
        ("docs/name\nwith-newline.md", "false"),
    ],
)
def test_quality_path_selection(tmp_path: Path, path: str, expected: str) -> None:
    """Select checks using the full PR diff, including paths containing newlines."""

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "base", "--allow-empty")
    base = git("rev-parse", "HEAD")
    changed = tmp_path / path
    changed.parent.mkdir(parents=True, exist_ok=True)
    changed.write_text("change\n")
    git("add", "--", path)
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "change")
    head = git("rev-parse", "HEAD")
    result = subprocess.run(  # noqa: S603
        ["bash", str(SCRIPT), base, head],  # noqa: S607
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == expected


def test_quality_path_selection_fails_for_unknown_commit(tmp_path: Path) -> None:
    """A missing diff cannot silently permit skipping checks."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)  # noqa: S607
    result = subprocess.run(  # noqa: S603
        ["bash", str(SCRIPT), "missing", "also-missing"],  # noqa: S607
        cwd=tmp_path,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert b"fatal" in result.stderr
