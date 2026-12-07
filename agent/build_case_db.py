"""Phase 4, Step 1: the case database the investigator agent works from.

Run (from the project folder, after graph/train_aml_model.py):   python agent/build_case_db.py
Writes data/aml/cases.duckdb (~50 MB), small enough to ship with the live demo.

What a bank's investigation system would hold on the morning of 11 Sep:
  transfers     every transfer (1-10 Sep) that touches a flagged account or one of its neighbours,
                with the model's score for the 9-10 Sep transfers it scored
  cases         flagged transfers joined into groups of connected accounts (one row per transfer);
                a lone alert is a case with one transfer
  features      the model's input row for the scored transfers, so the agent can ask "why flagged?"
  alert_stats   how often past alerts (7-8 Sep, the validation days) turned out to be laundering, by
                case size and model score: the "hit rate" an investigations team keeps
  ground_truth  the dataset's labels. ONLY the evaluation reads this table; the agent's tools never do.
"""
import json
from pathlib import Path

import sys

import duckdb
import networkx as nx
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from tools import score_band, size_segment  # noqa: E402

AML, REPORTS = Path("data/aml"), Path("reports")
TEST_START = 8 * 1440  # minute 11520 = 9 Sep 00:00
DB = AML / "cases.duckdb"


DB.unlink(missing_ok=True)
thr = json.loads((REPORTS / "aml_results.json").read_text())["B. transaction + graph"]["threshold"]

con = duckdb.connect(str(DB))
src = f"'{AML / 'features.parquet'}'"
n_before = con.execute(f"select count(*) from {src} where minute < {TEST_START}").fetchone()[0]

# 1. scores for the test days; txn_id = row number in features.parquet (stable across scripts)
p = pd.read_parquet(REPORTS / "aml_predictions_test.parquet")
p["txn_id"] = [f"T{n_before + i}" for i in range(len(p))]
con.register("p_df", p[["txn_id", "score_graph", "flag"]])
con.execute("create temp table scores as select * from p_df")

# 2. cases: connected groups of accounts among the flagged transfers
fl = p[p["flag"]]
g = nx.Graph()
g.add_edges_from(zip(fl["src"], fl["dst"]))
comps = sorted(nx.connected_components(g), key=lambda c: -fl["src"].isin(c).sum())
acc_case = {a: f"C{i + 1:03d}" for i, c in enumerate(comps) for a in c}
cases = pd.DataFrame({"txn_id": fl["txn_id"], "case_id": fl["src"].map(acc_case)})
con.register("c_df", cases)
con.execute("create table cases as select * from c_df")

# 3. transfers around the flagged accounts (their neighbours too, so the agent can widen the search)
flagged = pd.Series(pd.concat([fl["src"], fl["dst"]]).unique(), name="a")
con.register("fa_df", flagged.to_frame())
con.execute(f"""create temp table nb as select distinct a from (
    select dst a from {src} where src in (select a from fa_df)
    union select src from {src} where dst in (select a from fa_df)
    union select a from fa_df)""")
con.execute(f"""create table transfers as
    select 'T' || rn as txn_id, minute,
           strftime(timestamp '2022-09-01' + to_minutes(minute::bigint), '%Y-%m-%d %H:%M') as time,
           src, dst, round(amount, 2) as amount, "Payment Currency" as currency, "Payment Format" as format
    from (select row_number() over () - 1 as rn, * from {src})
    where src in (select a from nb) or dst in (select a from nb)""")
con.execute("""create table t2 as select t.*, round(s.score_graph, 4) as model_score, coalesce(s.flag, false) as flagged
               from transfers t left join scores s using (txn_id) order by minute""")
con.execute("drop table transfers; alter table t2 rename to transfers")

# 4. model inputs for the scored transfers in the table (for SHAP explanations)
feat_cols = [c for c in con.execute(f"select * from {src} limit 0").df().columns
             if c not in ("minute", "src", "dst", "amount", "Payment Currency", "Payment Format", "label", "pattern", "attempt")]
cols = ", ".join(f'"{c}"' for c in feat_cols)
con.execute(f"""create table features as select txn_id, {cols} from
    (select 'T' || (row_number() over () - 1) as txn_id, * from {src})
    where txn_id in (select txn_id from transfers where model_score is not null)""")

# 5. labels, kept apart for evaluation only
con.execute(f"""create table ground_truth as select txn_id, label, pattern, attempt from
    (select 'T' || (row_number() over () - 1) as txn_id, * from {src})
    where txn_id in (select txn_id from transfers)""")
con.execute("create table meta as select ? as threshold, ? as data_end", [thr, "2022-09-10 23:59"])

# 6. hit rates of past alerts: score the validation days (7-8 Sep) with the same model, group the
#    flagged transfers into cases the same way, and count how many turned out to be laundering
import numpy as np
import xgboost as xgb
booster = xgb.Booster()
booster.load_model("models/aml_xgb_graph.json")
names = booster.feature_names
v = pd.read_parquet(AML / "features.parquet", columns=names + ["minute", "src", "dst", "label"],
                    filters=[("minute", ">=", 6 * 1440), ("minute", "<", TEST_START)])
v["score"] = booster.predict(xgb.DMatrix(v[names].astype(np.float32), feature_names=names))
vf = v[v["score"] >= thr][["src", "dst", "score", "label"]].copy()
del v
gv = nx.Graph()
gv.add_edges_from(zip(vf["src"], vf["dst"]))
comp = {a: i for i, c in enumerate(nx.connected_components(gv)) for a in c}
vf["case"] = vf["src"].map(comp)
vc = vf.groupby("case").agg(size=("label", "size"), top_score=("score", "max"), laundering=("label", "mean"))
vc["segment"] = vc["size"].map(size_segment)
vc["band"] = vc["top_score"].map(score_band)
stats = vc.groupby(["segment", "band"]).agg(past_cases=("size", "size"),
                                            confirmed=("laundering", lambda x: int((x >= 0.5).sum()))).reset_index()
seg_all = vc.groupby("segment").agg(past_cases=("size", "size"), confirmed=("laundering", lambda x: int((x >= 0.5).sum())))
stats = pd.concat([stats, seg_all.reset_index().assign(band="any")])
stats["hit_rate"] = (stats["confirmed"] / stats["past_cases"]).round(3)
con.register("s_df", stats)
con.execute("create table alert_stats as select * from s_df")
print("hit rates of past alerts (7-8 Sep):")
print(stats[stats.band == "any"].to_string(index=False))

for t in ["transfers", "cases", "features", "ground_truth"]:
    print(f"{t:<13}{con.execute(f'select count(*) from {t}').fetchone()[0]:>9,} rows")
summary = con.execute("""select count(distinct case_id) n, sum(case when k > 1 then 1 else 0 end) from
    (select case_id, count(*) k from cases group by 1)""").fetchone()
print(f"{summary[0]:,} cases ({summary[1]:,} with 2+ transfers)")
con.close()
print(f"saved {DB} ({DB.stat().st_size / 1e6:.0f} MB)")
