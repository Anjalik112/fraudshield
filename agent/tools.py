"""Phase 4, Step 2: the investigator's tools.

Plain Python functions over data/aml/cases.duckdb, each returning a small JSON-able dict, so the
same tools work for the LangGraph agent, the baseline, tests, and a FastAPI endpoint later.
Every fact an agent can cite carries an ID (txn_id, account, case_id): that is what lets the
report verifier check the agent's claims. None of these tools reads the ground_truth table.
"""
import os
from collections import defaultdict

import duckdb
import networkx as nx
import numpy as np
import xgboost as xgb

# plain-English names for the model's features, for explanations an analyst can read
FEATURE_NAMES = {
    "log_amount": "transfer amount (log)", "hour": "hour of day", "weekday": "day of week",
    "self_transfer": "sender and receiver are the same account", "cross_bank": "sender and receiver at different banks",
    "currency_change": "currency changes in the transfer", "round_amount": "round amount",
    "fmt_ach": "paid by ACH", "fmt_bitcoin": "paid in Bitcoin", "fmt_cash": "paid in cash", "fmt_cheque": "paid by cheque",
    "fmt_credit_card": "paid by credit card", "fmt_reinvestment": "reinvestment", "fmt_wire": "paid by wire",
    "src_out_deg": "sender's number of past outgoing transfers", "src_out_distinct": "sender's number of past payees",
    "src_in_deg": "sender's number of past incoming transfers", "src_in_distinct": "sender's number of past payers",
    "dst_in_deg": "receiver's number of past incoming transfers", "dst_in_distinct": "receiver's number of past payers",
    "dst_out_deg": "receiver's number of past outgoing transfers", "dst_out_distinct": "receiver's number of past payees",
    "src_in_24h": "transfers into the sender in the last 24h", "src_out_24h": "transfers out of the sender in the last 24h",
    "dst_in_24h": "transfers into the receiver in the last 24h", "dst_out_24h": "transfers out of the receiver in the last 24h",
    "src_forward_ratio_24h": "this amount vs money the sender received in the last 24h (pass-through)",
    "src_mins_since_in": "minutes since the sender last received money",
    "dst_mins_since_in": "minutes since the receiver last received money",
    "pair_prior_txns": "earlier transfers between this pair", "reverse_edge": "receiver has paid the sender before",
    "cycle3": "money could return to the sender in 3 steps",
    "src_out_distinct_24h": "distinct payees of the sender in the last 24h",
    "dst_in_distinct_24h": "distinct payers of the receiver in the last 24h",
    "src_mins_since_out": "minutes since the sender last sent money",
    "dst_mins_since_out": "minutes since the receiver last sent money",
    "src_ach_out_share": "share of the sender's payments made by ACH", "src_ach_in_share": "share of the sender's income by ACH",
    "dst_ach_in_share": "share of the receiver's income by ACH",
    "amount_vs_src_usual": "how unusual this amount is for the sender",
}
for c in ["us_dollar", "euro", "yuan", "bitcoin", "rupee", "yen", "ruble"]:
    FEATURE_NAMES[f"cur_{c}"] = f"paid in {c.replace('_', ' ')}"

def size_segment(n):
    return "lone alert" if n == 1 else "2 transfers" if n == 2 else "3-4 transfers" if n <= 4 else "5+ transfers"


def score_band(s):
    return "0.999+" if s >= 0.999 else "0.99-0.999" if s >= 0.99 else "0.95-0.99" if s >= 0.95 else "below 0.95"


TXN_COLS = "txn_id, time, src, dst, amount, currency, format, round(model_score::double, 4) as model_score, flagged"


class Investigator:
    def __init__(self, db=None, model=None):
        db = db or os.getenv("FRAUDSHIELD_DB", "data/aml/cases.duckdb")
        model = model or os.getenv("FRAUDSHIELD_MODEL", "models/aml_xgb_graph.json")
        self.con = duckdb.connect(str(db), read_only=True)
        self.booster = xgb.Booster()
        self.booster.load_model(str(model))
        self.threshold = self.con.execute("select threshold from meta").fetchone()[0]

    def _rows(self, sql, params=()):
        df = self.con.execute(sql, list(params)).df()
        return df.replace({np.nan: None}).to_dict("records")

    # ---------------------------------------------------------------- tools
    def get_case(self, case_id: str) -> dict:
        """The flagged transfers and accounts in a case (a group of connected flagged transfers)."""
        t = self._rows(f"""select {TXN_COLS} from transfers join cases using (txn_id)
                           where case_id = ? order by minute""", [case_id])
        if not t:
            return {"error": f"no case {case_id}"}
        accounts = sorted({r["src"] for r in t} | {r["dst"] for r in t})
        return {"case_id": case_id, "n_transfers": len(t), "n_accounts": len(accounts), "accounts": accounts,
                "first": t[0]["time"], "last": t[-1]["time"], "currencies": sorted({r["currency"] for r in t}),
                "transfers": t[:40], "truncated": len(t) > 40}

    def account_history(self, account: str, limit: int = 15) -> dict:
        """Everything known about an account: activity in and out over 1-10 Sep, counterparties, flags."""
        s = self.con.execute("""select
              count(*) filter (where src = ?1) n_out, count(*) filter (where dst = ?1) n_in,
              count(distinct dst) filter (where src = ?1) payees, count(distinct src) filter (where dst = ?1) payers,
              count(*) filter (where flagged) n_flagged, min(time) first_seen, max(time) last_seen,
              count(*) filter (where src = ?1 and dst = ?1) self_transfers
            from transfers where src = ?1 or dst = ?1""", [account]).fetchone()
        if not s[0] and not s[1]:
            return {"error": f"no transfers for account {account}"}
        by_cur = self._rows("""select currency, round(sum(amount) filter (where dst = ?1), 2) total_in,
                                      round(sum(amount) filter (where src = ?1), 2) total_out
                               from transfers where src = ?1 or dst = ?1 group by 1 order by 1""", [account])
        fmts = self._rows("""select format, count(*) n from transfers where src = ?1 or dst = ?1
                             group by 1 order by 2 desc""", [account])
        recent = self._rows(f"""select {TXN_COLS} from transfers where src = ?1 or dst = ?1
                                order by flagged desc, minute desc limit ?2""", [account, limit])
        case = self.con.execute("""select distinct case_id from cases join transfers using (txn_id)
                                   where src = ? or dst = ?""", [account, account]).fetchall()
        keys = ["n_out", "n_in", "distinct_payees", "distinct_payers", "n_flagged", "first_seen", "last_seen",
                "self_transfers"]
        return {"account": account, **dict(zip(keys, s)), "totals_by_currency": by_cur, "formats": fmts,
                "cases": [c[0] for c in case], "transfers_flagged_first": recent}

    def explain_transfer(self, txn_id: str, top: int = 6) -> dict:
        """Why the model scored a transfer as it did: the features that pushed the score up or down."""
        row = self.con.execute("select * from features where txn_id = ?", [txn_id]).df()
        if row.empty:
            return {"error": f"{txn_id} was not scored by the model (only 9-10 Sep transfers are)"}
        names = self.booster.feature_names
        x = row[names].to_numpy(np.float32)
        contrib = self.booster.predict(xgb.DMatrix(x, feature_names=names), pred_contribs=True)[0][:-1]
        score = float(self.booster.predict(xgb.DMatrix(x, feature_names=names))[0])
        order = np.argsort(-np.abs(contrib))[:top]
        return {"txn_id": txn_id, "model_score": round(score, 4), "threshold": round(self.threshold, 4),
                "flagged": score >= self.threshold,
                "top_reasons": [{"feature": FEATURE_NAMES.get(names[i], names[i]), "value": round(float(x[0, i]), 3),
                                 "effect": "raises risk" if contrib[i] > 0 else "lowers risk",
                                 "strength": round(float(abs(contrib[i])), 3)} for i in order]}

    def expand_network(self, account: str, limit: int = 20) -> dict:
        """The account's direct counterparties: volume with each, and whether they are flagged or in a case."""
        rows = self._rows("""with e as (

              select case when src = ?1 then dst else src end as counterparty,
                     case when src = ?1 then 'sent to' else 'received from' end as direction, txn_id, amount, flagged
              from transfers where (src = ?1 or dst = ?1) and src <> dst)
            select counterparty, direction, count(*) n, round(sum(amount), 2) total, sum(flagged::int)::int n_flagged,
                   (select string_agg(distinct c.case_id, ',') from cases c join transfers t using (txn_id)
                    where t.src = e.counterparty or t.dst = e.counterparty) cases
            from e group by 1, 2 order by n_flagged desc, n desc limit ?2""", [account, limit])
        linked = sorted({c for r in rows if r["cases"] for c in r["cases"].split(",")})
        return {"account": account, "n_counterparties_shown": len(rows), "counterparties": rows,
                "linked_cases": linked}

    def alert_statistics(self, case_id: str) -> dict:
        """How often past alerts like this case (same size, similar model score) turned out to be laundering."""
        r = self.con.execute("""select count(*), max(model_score) from transfers join cases using (txn_id)
                                where case_id = ?""", [case_id]).fetchone()
        if not r[0]:
            return {"error": f"no case {case_id}"}
        seg, band = size_segment(r[0]), score_band(r[1])
        rows = {b: (n, c, h) for b, n, c, h in self.con.execute(
            "select band, past_cases, confirmed, hit_rate from alert_stats where segment = ?", [seg]).fetchall()}
        n, c, h = rows.get(band) if rows.get(band, (0,))[0] >= 10 else rows["any"]
        used = band if rows.get(band, (0,))[0] >= 10 else "any score"
        return {"case_id": case_id, "case_size": seg, "top_model_score": round(float(r[1]), 4),
                "compared_with": f"past alerts (7-8 Sep) of size '{seg}', score band {used}",
                "past_cases": int(n), "confirmed_laundering": int(c), "hit_rate": float(h),
                "note": "a base rate, not a verdict on this case"}

    def match_typology(self, case_id: str) -> dict:
        """Check the case's money flow against known laundering shapes, with the evidence for each."""
        t = self.con.execute("""select txn_id, minute, src, dst, amount from transfers join cases using (txn_id)
                                where case_id = ? order by minute""", [case_id]).fetchall()
        if not t:
            return {"error": f"no case {case_id}"}
        g = nx.MultiDiGraph()
        for txn, m, s, d, a in t:
            g.add_edge(s, d, txn=txn, minute=m, amount=a)
        found = []
        simple = nx.DiGraph(g)
        for n in g.nodes:
            ins, outs = set(simple.predecessors(n)) - {n}, set(simple.successors(n)) - {n}
            if len(ins) >= 3:
                found.append({"pattern": "fan-in", "hub": n, "from_accounts": len(ins),
                              "evidence": [d["txn"] for *_, d in g.in_edges(n, data=True)][:10]})
            if len(outs) >= 3:
                found.append({"pattern": "fan-out", "hub": n, "to_accounts": len(outs),
                              "evidence": [d["txn"] for *_, d in g.out_edges(n, data=True)][:10]})
            # pass-through: money in, then out again within 24h
            tin = [(d["minute"], d["txn"]) for *_, d in g.in_edges(n, data=True)]
            tout = [(d["minute"], d["txn"]) for *_, d in g.out_edges(n, data=True)]
            pairs = [(a[1], b[1]) for a in tin for b in tout if 0 <= b[0] - a[0] <= 1440]
            if pairs and ins and outs:
                found.append({"pattern": "pass-through (in, then out within 24h)", "account": n,
                              "evidence": sorted({x for p in pairs[:5] for x in p})})
        cycles = [c for c in nx.simple_cycles(simple, length_bound=8) if len(c) >= 2][:3]
        for c in cycles:
            ev = [g.get_edge_data(c[i], c[(i + 1) % len(c)])[0]["txn"] for i in range(len(c))]
            found.append({"pattern": "cycle (money returns to where it started)", "accounts": c, "evidence": ev})
        # scatter-gather: A -> several middle accounts -> B (gather-scatter is the reverse shape)
        mids = defaultdict(set)
        for s in simple.nodes:
            for m in simple.successors(s):
                for d in simple.successors(m):
                    if d != s:
                        mids[(s, d)].add(m)
        for (s, d), ms in mids.items():
            if len(ms) >= 2:
                ev = [g.get_edge_data(s, m)[0]["txn"] for m in ms] + [g.get_edge_data(m, d)[0]["txn"] for m in ms]
                found.append({"pattern": "scatter-gather (one source, several middle accounts, one destination)",
                              "source": s, "destination": d, "middle_accounts": len(ms), "evidence": ev[:10]})
        longest = nx.dag_longest_path(simple) if nx.is_directed_acyclic_graph(simple) else []
        if len(longest) >= 4:
            ev = [g.get_edge_data(longest[i], longest[i + 1])[0]["txn"] for i in range(len(longest) - 1)]
            found.append({"pattern": "layering chain (money passed along several accounts)", "accounts": longest,
                          "evidence": ev})
        span_h = round((t[-1][1] - t[0][1]) / 60, 1)
        return {"case_id": case_id, "n_transfers": len(t), "n_accounts": g.number_of_nodes(), "hours_spanned": span_h,
                "patterns_found": found or [{"pattern": "none of the known shapes",
                                             "note": "a single transfer or an unstructured group"}]}


TOOL_DOCS = {n: getattr(Investigator, n).__doc__ for n in
             ["get_case", "alert_statistics", "account_history", "explain_transfer", "expand_network",
              "match_typology"]}

if __name__ == "__main__":
    import json
    import sys
    inv = Investigator()
    case = sys.argv[1] if len(sys.argv) > 1 else "C001"
    print(json.dumps(inv.match_typology(case), indent=1, default=str)[:3000])
