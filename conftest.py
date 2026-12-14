"""pytest setup: the agent's modules on the path, and a database to test against.

The full case database (data/aml/cases.duckdb, built by agent/build_case_db.py) is not on GitHub.
When it is missing (as in CI), the tests use tests/fixtures/mini_cases.duckdb, a small slice of it.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path[:0] = [str(ROOT / "agent")]
FULL = ROOT / "data" / "aml" / "cases.duckdb"
os.environ.setdefault("FRAUDSHIELD_DB", str(FULL if FULL.exists() else ROOT / "tests" / "fixtures" / "mini_cases.duckdb"))
os.environ.setdefault("FRAUDSHIELD_MODEL", str(ROOT / "models" / "aml_xgb_graph.json"))
os.environ.setdefault("LLM_BACKEND", "fake")   # tests never call a real LLM
