"""Build tests/fixtures/mini_cases.duckdb: a small slice of data/aml/cases.duckdb so the tests and CI
run without the 600 MB dataset (which is not on GitHub).  Run from the project folder:
    python tests/make_fixture_db.py
It keeps a few cases, every transfer that touches their accounts, their model features, and the
small lookup tables. The same tests run against the full database when it is present.
"""
from pathlib import Path

import duckdb

CASES = ["C001", "C003", "C020", "C042", "C074", "C106"]
SRC, OUT = Path("data/aml/cases.duckdb"), Path("tests/fixtures/mini_cases.duckdb")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.unlink(missing_ok=True)
con = duckdb.connect(str(OUT))
con.execute(f"attach '{SRC}' as src (read_only)")
ids = ",".join(f"'{c}'" for c in CASES)
con.execute(f"create table cases as select * from src.cases where case_id in ({ids})")
con.execute("""create table accts as select distinct a from (
                 select src a from src.transfers join cases using (txn_id)
                 union select dst from src.transfers join cases using (txn_id))""")
con.execute("create table transfers as select * from src.transfers where src in (select a from accts) or dst in (select a from accts)")
# cases of other alerts that touch these accounts, so account_history's 'cases' list stays truthful
con.execute("""insert into cases select * from src.cases where txn_id in (select txn_id from transfers)
               and case_id not in (select case_id from cases)""")
con.execute("create table features as select * from src.features where txn_id in (select txn_id from transfers)")
con.execute("create table ground_truth as select * from src.ground_truth where txn_id in (select txn_id from cases)")
for t in ("meta", "alert_stats"):
    con.execute(f"create table {t} as select * from src.{t}")
con.execute("drop table accts")
print({t: con.execute(f"select count(*) from {t}").fetchone()[0]
       for t in ("cases", "transfers", "features", "ground_truth", "alert_stats")})
con.close()
print(f"{OUT}: {OUT.stat().st_size / 1e6:.1f} MB")
