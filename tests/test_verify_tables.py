"""Smoke test ensuring companion verification checks pass against archived CSVs/JSONs."""
import subprocess
import sys
from pathlib import Path


def test_verify_tables_passes() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, str(repo_root / "verify_tables.py")],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"verify_tables.py failed:\n{res.stdout}\n{res.stderr}"
    assert "ALL TABLE VERIFICATIONS PASS" in res.stdout
