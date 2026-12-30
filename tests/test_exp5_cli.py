"""Smoke-check EXP-5 CLI without re-running existing JSCC training."""
import subprocess
import sys
from pathlib import Path


def test_exp5_command_line_help():
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_exp5.py"), "--help"],
        cwd=root, capture_output=True, text=True, timeout=30, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--out" in proc.stdout
