"""
`uv sync --locked` works on the oldest uv that pyproject's `required-version` admits, not only on
the uv that wrote the lock (#164 device run, 2026-11-30: uv 0.9.18 refused a lock written by 0.12
because pyproject set a non-default `prerelease` mode that the lock did not record).
"""
import re
import shutil
import subprocess
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def minimum_uv():
    uv = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]
    match = re.fullmatch(r">=\s*([0-9.]+)", uv.get("required-version", ""))
    assert match, "pyproject [tool.uv] must state required-version as >=X.Y.Z"
    return match.group(1)


def check_lock_with(version):
    uv = shutil.which("uv")
    assert uv, "uv is not on PATH"
    return subprocess.run(
        [uv, "tool", "run", "--from", f"uv=={version}", "uv", "lock", "--check"],
        cwd=ROOT, capture_output=True, text=True,
    )


def test_the_lock_is_accepted_by_the_oldest_supported_uv():
    result = check_lock_with(minimum_uv())
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_lock_is_accepted_by_the_uv_of_the_device_run():
    result = check_lock_with("0.9.18")
    assert result.returncode == 0, result.stdout + result.stderr
