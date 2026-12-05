"""Exercise the workspace sync command without downloading packages."""

import os
import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("detected", "requested", "expected"),
    [
        ("13.2", "auto", "cuda"),
        ("14.0", "auto", "cuda"),
        ("13.1", "auto", "cpu"),
        ("", "auto", "cpu"),
        ("13.2", "cpu", "cpu"),
        ("", "cuda", "cuda"),
    ],
)
def test_sync_selects_backend(tmp_path: Path, detected: str, requested: str, expected: str) -> None:
    """Use the driver version unless the developer explicitly selects a backend."""
    (tmp_path / "nvidia-smi").write_text(f"#!/bin/sh\necho 'CUDA Version: {detected}'\n")
    (tmp_path / "uv").write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    for executable in tmp_path.iterdir():
        executable.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    result = subprocess.run(  # noqa: S603
        ["/bin/bash", "scripts/sync.sh", requested], capture_output=True, text=True, env=env, check=True
    )
    assert f"--extra\n{expected}\n" in result.stdout


def test_sync_rejects_unknown_backend() -> None:
    """Reject a typo instead of silently selecting a backend."""
    result = subprocess.run(["/bin/bash", "scripts/sync.sh", "bogus"], capture_output=True, text=True, check=False)
    assert result.returncode != 0
