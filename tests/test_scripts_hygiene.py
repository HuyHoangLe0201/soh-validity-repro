"""Hygiene and standalone import smoke tests for companion repository scripts."""
import ast
import importlib
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def test_scripts_ast_and_no_private_paths() -> None:
    scripts = sorted(SCRIPTS_DIR.glob("*.py"))
    assert len(scripts) >= 30
    for sp in scripts:
        txt = sp.read_text(encoding="utf-8")
        ast.parse(txt, filename=str(sp))
        assert not re.search(r"\bmajor_rev_r\d+\.", txt), f"Stale package import in {sp.name}"
        assert not re.search(r"[A-Za-z]:[/\\]Users[/\\]|/Users/|/home/", txt), f"Private path leak in {sp.name}"


def test_key_scripts_import_cleanly_without_side_effects() -> None:
    for k in ("SOH_SCRATCH", "SOH_WORK_ROOT", "SOH_REPO_ROOT"):
        os.environ.pop(k, None)
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    for mod in (
        "r32_common",
        "run_tabular_experiments",
        "r2_exp01_donor_and_fixed_dose",
        "r3_exp01_donor_and_ci",
        "exp_r17_pnas_insights",
        "diag_r18_balance_and_abs",
        "diag_r20_checks",
        "build_lit_screening_provenance_r32",
    ):
        importlib.import_module(mod)
    assert not (REPO_ROOT / "new_results").exists(), "Importing scripts must not create stray new_results/"


def test_all_eleven_figures_present() -> None:
    expected = [f"fig0{i}.pdf" for i in range(1, 10)] + ["figS01.pdf", "figS05.pdf"]
    for fn in expected:
        assert (REPO_ROOT / "figures" / fn).exists(), f"Missing figure PDF: {fn}"
