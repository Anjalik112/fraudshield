"""Builds kaggle/fraudshield_real_data.ipynb from the cells below (python kaggle/build_notebook.py)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# FraudShield on real data: Elliptic (GraphSAGE vs XGBoost) and IEEE-CIS

**Before running:** Settings → Accelerator **GPU T4 x1**, Internet **on**. Add Input → search and add
**`ellipticco/elliptic-data-set`** (dataset) and **`ieee-fraud-detection`** (competition: accept its rules first).
Then *Run All* (about 20–30 min). Download `/kaggle/working/fraudshield_real_results.zip` at the end.

Every split is by **time**: a model never trains on anything that happens after what it is tested on.
""")

code("""
!pip -q install torch_geometric
import glob, json, os, time, zipfile
import numpy as np, pandas as pd, torch, xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
OUT = '/kaggle/working'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    assert hits, f'{name} not found: add the dataset under Add Input'
    return hits[0]
RESULTS = {}
print('device', DEV, '| torch', torch.__version__)
""")

md("""
## Part 1: Elliptic (real Bitcoin transactions, illicit vs licit)

203,769 transactions in 49 time steps (about two weeks each), 234,355 payment-flow edges, 166 features
(94 about the transaction itself, 72 aggregated from neighbours). About 2% are labelled illicit, 21% licit, the rest unknown.

Standard protocol (Weber et al., 2019): **train on time steps 1–34, test on 35–49**, metric = F1 of the illicit class.
Here steps 30–34 are held out from training to choose each model's threshold, so the test set is never used for tuning.
Known effect: a dark market shut down at step 43 and every model in the paper fails after it. We report per-step F1 to show it.
""")

code("""
feat = pd.read_csv(find('elliptic_txs_features.csv'), header=None)
cls = pd.read_csv(find('elliptic_txs_classes.csv'))
edges = pd.read_csv(find('elliptic_txs_edgelist.csv'))
feat.columns = ['txId', 'step'] + [f'local_{i}' for i in range(93)] + [f'agg_{i}' for i in range(feat.shape[1] - 95)]
df = feat.merge(cls, on='txId').copy()
df['y'] = df['class'].map({'1': 1, '2': 0, 1: 1, 2: 0}).fillna(-1).astype(int)   # -1 = unknown
idx = pd.Series(np.arange(len(df)), index=df.txId)
LOCAL = ['step'] + [c for c in df if c.startswith('local_')]
ALL = LOCAL + [c for c in df if c.startswith('agg_')]
lab = df.y >= 0
tr = lab & (df.step <= 29); va = lab & df.step.between(30, 34); te = lab & (df.step >= 35)
print(f'{len(df):,} tx, {len(edges):,} edges | labelled: train {tr.sum():,} (illicit {df.y[tr].mean():.1%}), '
      f'val {va.sum():,}, test {te.sum():,} (illicit {df.y[te].mean():.1%})')
""")

code("""
def best_threshold(y, p):
    # threshold with the best illicit F1 on the validation steps
    grid = np.linspace(0.05, 0.95, 91)
    f = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f))])

def scores(y, p, t):
    return {'PR_AUC': round(average_precision_score(y, p), 4), 'F1': round(f1_score(y, p >= t), 4),
            'precision': round(precision_score(y, p >= t, zero_division=0), 4),
            'recall': round(recall_score(y, p >= t), 4), 'threshold': round(t, 2)}

def per_step_f1(p, t):
    d = df[te].assign(p=p)
    return {int(s): round(f1_score(g.y, g.p >= t, zero_division=0), 3) for s, g in d.groupby('step')}

def fit_xgb(cols, seed=0, extra=None):
    X = df[cols].values if extra is None else np.hstack([df[cols].values, extra])
    m = xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.7,
                          eval_metric='aucpr', early_stopping_rounds=50, device=DEV, random_state=seed)
    m.fit(X[tr], df.y[tr], eval_set=[(X[va], df.y[va])], verbose=False)
    return m.predict_proba(X)[:, 1]

def summarise(rs):
    agg = {k: f"{np.mean([r[k] for r in rs]):.3f} ± {np.std([r[k] for r in rs]):.3f}" for k in ('PR_AUC', 'F1', 'precision', 'recall')}
    agg['per_step_F1'] = {s: round(float(np.mean([r['per_step_F1'][s] for r in rs])), 3) for s in rs[0]['per_step_F1']}
    agg['seeds'] = len(rs)
    return agg

ell = {}
for name, cols in [('XGBoost, local features', LOCAL), ('XGBoost, all features', ALL)]:
    rs = []
    for seed in range(5):   # same 5 seeds as the GNN, so the comparison is fair
        p = fit_xgb(cols, seed)
        t = best_threshold(df.y[va], p[va])
        rs.append({**scores(df.y[te], p[te], t), 'per_step_F1': per_step_f1(p[te], t)})
    ell[name] = summarise(rs)
    print(name, {k: v for k, v in ell[name].items() if k != 'per_step_F1'})
""")

md("""
### GraphSAGE

Two GraphSAGE layers over the payment graph (edges made undirected), full-batch, trained only on labelled
nodes in steps 1–29, early-stopped on steps 30–34. Class weights handle the 1:9 imbalance.
Every model (XGBoost too) runs with five seeds, reported as mean ± std, so differences are not luck of one run.
""")

code("""
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_undirected
import torch.nn.functional as F

src = torch.tensor(idx[edges.txId1].values); dst = torch.tensor(idx[edges.txId2].values)
EI = to_undirected(torch.stack([src, dst])).to(DEV)

class SAGE(torch.nn.Module):
    def __init__(self, d_in, h=128, p=0.3):
        super().__init__()
        self.c1, self.c2, self.out, self.p = SAGEConv(d_in, h), SAGEConv(h, h), torch.nn.Linear(h, 1), p
    def forward(self, x, ei, emb=False):
        x = F.dropout(F.relu(self.c1(x, ei)), self.p, self.training)
        h = F.relu(self.c2(x, ei))
        return h if emb else self.out(F.dropout(h, self.p, self.training)).squeeze(-1)

def train_sage(cols, seed, epochs=400):
    torch.manual_seed(seed); np.random.seed(seed)
    X = df[cols].values.astype('float32')
    mu, sd = X[tr.values].mean(0), X[tr.values].std(0) + 1e-6          # scale with training statistics only
    X = torch.tensor((X - mu) / sd).to(DEV)
    y = torch.tensor(df.y.clip(lower=0).values, dtype=torch.float32).to(DEV)
    mtr = torch.tensor(tr.values).to(DEV)
    pos_w = torch.tensor((1 - df.y[tr].mean()) / df.y[tr].mean()).to(DEV)
    model = SAGE(X.shape[1]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    best, best_state, wait = -1, None, 0
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(X, EI)[mtr], y[mtr], pos_weight=pos_w)
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(X, EI)).cpu().numpy()
        ap = average_precision_score(df.y[va], p[va.values])
        if ap > best:
            best, best_state, wait = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 50:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(X, EI)).cpu().numpy(); emb = model(X, EI, emb=True).cpu().numpy()
    return p, emb

runs = {'GraphSAGE, local features': [], 'GraphSAGE, all features': [], 'XGBoost + GraphSAGE embeddings (all features)': []}
t0 = time.time()
for seed in range(5):
    for name, cols in [('GraphSAGE, local features', LOCAL), ('GraphSAGE, all features', ALL)]:
        p, emb = train_sage(cols, seed)
        t = best_threshold(df.y[va], p[va])
        runs[name].append({**scores(df.y[te], p[te], t), 'per_step_F1': per_step_f1(p[te], t)})
        if name == 'GraphSAGE, all features':
            # hybrid: the GNN's node embeddings as extra features for XGBoost
            ph = fit_xgb(ALL, seed, extra=emb)
            th = best_threshold(df.y[va], ph[va])
            runs['XGBoost + GraphSAGE embeddings (all features)'].append(
                {**scores(df.y[te], ph[te], th), 'per_step_F1': per_step_f1(ph[te], th)})
    print(f'seed {seed} done, {time.time() - t0:.0f}s')

for name, rs in runs.items():
    ell[name] = summarise(rs)
    print(name, {k: v for k, v in ell[name].items() if k != 'per_step_F1'})
""")

code("""
rows = []
for name, r in ell.items():
    rows.append({'model': name, **{k: r[k] for k in ('PR_AUC', 'F1', 'precision', 'recall')},
                 'F1 steps 35-42': np.mean([v for s, v in r['per_step_F1'].items() if s < 43]).round(3),
                 'F1 steps 43-49 (after dark-market shutdown)': np.mean([v for s, v in r['per_step_F1'].items() if s >= 43]).round(3)})
ell_table = pd.DataFrame(rows); RESULTS['elliptic'] = ell
display(ell_table)
import matplotlib.pyplot as plt
plt.figure(figsize=(9, 4))
for name, r in ell.items():
    s = sorted(r['per_step_F1']); plt.plot(s, [r['per_step_F1'][k] for k in s], marker='o', ms=3, label=name)
plt.axvline(43, ls='--', c='grey'); plt.text(43.2, 0.05, 'dark market shut down', fontsize=8)
plt.xlabel('time step (test)'); plt.ylabel('illicit F1'); plt.legend(fontsize=7); plt.tight_layout()
plt.savefig(f'{OUT}/elliptic_f1_by_step.png', dpi=140); plt.show()
""")

md("""
## Part 2: IEEE-CIS (real e-commerce card transactions, Vesta)

590,540 card-not-present transactions over about 6 months, 3.5% fraud, 394 transaction columns plus an identity
table (device, browser) for about a quarter of them. Labels come from chargebacks, so they are real outcomes.

Split by time (`TransactionDT`): first 70% train, next 10% validation (threshold), last 20% test,
with no shuffling. We also train the same model on a **random** split to show how a random split changes the score.
""")

code("""
t0 = time.time()
tx = pd.read_csv(find('train_transaction.csv')); ide = pd.read_csv(find('train_identity.csv'))
ie = tx.merge(ide, on='TransactionID', how='left').sort_values('TransactionDT').reset_index(drop=True)
del tx, ide
print(f'{len(ie):,} rows, {ie.shape[1]} columns, fraud {ie.isFraud.mean():.2%}, loaded in {time.time() - t0:.0f}s')
n = len(ie); i_tr, i_va = int(n * 0.7), int(n * 0.8)
part = np.array(['train'] * i_tr + ['val'] * (i_va - i_tr) + ['test'] * (n - i_va))
print('days:', {p: (ie.TransactionDT[part == p].agg(['min', 'max']) / 86400).round(0).tolist() for p in ['train', 'val', 'test']})
""")

md("""
### Features

- raw columns, with categorical columns label-encoded (codes learned from the training rows only)
- time: hour of day, day of week; amount: log amount and cents part
- **card-holder key**: Vesta does not give a customer ID. A common proxy is `card1 + addr1 + (day − D1)`
  (D1 = days since the card was first seen, so day − D1 is the card's start day). From it: how many transactions
  this key has made **so far** and its mean amount **so far**, both computed in time order so no future rows leak in.
""")

code("""
y = ie.isFraud.values
day = ie.TransactionDT / 86400
ie['hour'] = (day * 24 % 24).astype(int); ie['dow'] = (day.astype(int) % 7)
ie['amt_log'] = np.log1p(ie.TransactionAmt); ie['amt_cents'] = (ie.TransactionAmt % 1).round(2)
ie['uid'] = ie.card1.astype(str) + '_' + ie.addr1.astype(str) + '_' + (day.astype(int) - ie.D1.fillna(0)).astype(int).astype(str)
g = ie.groupby('uid')
ie['uid_n_before'] = g.cumcount()                                                   # past rows only (time-sorted)
ie['uid_amt_mean_before'] = (g.TransactionAmt.cumsum() - ie.TransactionAmt) / ie.uid_n_before.replace(0, np.nan)
ie['amt_vs_uid_mean'] = ie.TransactionAmt / ie.uid_amt_mean_before
ie['card1_seen_in_train'] = ie.card1.isin(set(ie.card1[part == 'train'])).astype(int)

cat_cols = [c for c in ie.columns if not pd.api.types.is_numeric_dtype(ie[c]) and c != 'uid']
for c in cat_cols:
    codes = {v: i for i, v in enumerate(ie.loc[part == 'train', c].dropna().unique())}
    ie[c] = ie[c].map(codes).fillna(-1).astype('int32')
drop = ['isFraud', 'TransactionID', 'TransactionDT', 'uid']
RAW = [c for c in ie.columns if c not in drop and not c.startswith(('uid_', 'amt_', 'hour', 'dow', 'card1_seen'))]
ENG = [c for c in ie.columns if c not in drop]
print(len(RAW), 'raw features,', len(ENG), 'with engineered')
""")

code("""
def fit_ie(cols, train_idx, val_idx, seed=0):
    X = ie[cols].astype('float32').values
    m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=9, subsample=0.8, colsample_bytree=0.5,
                          eval_metric='aucpr', early_stopping_rounds=100, device=DEV, random_state=seed,
                          tree_method='hist')
    m.fit(X[train_idx], y[train_idx], eval_set=[(X[val_idx], y[val_idx])], verbose=False)
    return m, m.predict_proba(X)[:, 1]

def ie_scores(idx, p, t):
    return {'PR_AUC': round(average_precision_score(y[idx], p[idx]), 4), 'ROC_AUC': round(roc_auc_score(y[idx], p[idx]), 4),
            'F1': round(f1_score(y[idx], p[idx] >= t), 4), 'precision': round(precision_score(y[idx], p[idx] >= t), 4),
            'recall': round(recall_score(y[idx], p[idx] >= t), 4), 'threshold': round(t, 2)}

TR, VA, TE = np.where(part == 'train')[0], np.where(part == 'val')[0], np.where(part == 'test')[0]
ieee = {}
for name, cols in [('XGBoost, raw columns', RAW), ('XGBoost, + card-holder and time features', ENG)]:
    t0 = time.time(); m, p = fit_ie(cols, TR, VA)
    t = best_threshold(y[VA], p[VA])
    ieee[name] = {**ie_scores(TE, p, t), 'trees': int(m.best_iteration), 'seconds': round(time.time() - t0)}
    print(name, ieee[name])
    if 'card-holder' in name:
        best_model, best_p, best_t = m, p, t

# the same model on a random split, to show how a random split changes the score
rng = np.random.default_rng(0); perm = rng.permutation(n)
r_tr, r_va, r_te = perm[:i_tr], perm[i_tr:i_va], perm[i_va:]
_, pr = fit_ie(ENG, r_tr, r_va)
ieee['same model, RANDOM split (optimistic, for comparison only)'] = ie_scores(r_te, pr, best_threshold(y[r_va], pr[r_va]))
print(ieee['same model, RANDOM split (optimistic, for comparison only)'])
""")

md("""
### Cost-based threshold

Same idea as the PaySim model: a missed fraud costs its amount, a false alarm costs a review
(amounts are in US dollars; a review is assumed to cost $3, about 10 minutes of an analyst's time).
The threshold is chosen on validation days and then applied unchanged to the test days.
""")

code("""
REVIEW = 3.0
amt = ie.TransactionAmt.values
def cost(idx, t):
    flag = best_p[idx] >= t
    missed = amt[idx][(y[idx] == 1) & ~flag].sum(); alarms = (flag & (y[idx] == 0)).sum()
    return missed + REVIEW * flag.sum(), missed, alarms
grid = np.linspace(0.01, 0.9, 90)
t_cost = float(grid[int(np.argmin([cost(VA, t)[0] for t in grid]))])
total, missed, alarms = cost(TE, t_cost)
fraud_amt = amt[TE][y[TE] == 1].sum()
ieee['cost_based'] = {'threshold': round(t_cost, 2), 'fraud_amount_test_usd': round(float(fraud_amt)),
                      'fraud_amount_caught_pct': round(100 * (1 - missed / fraud_amt), 1),
                      'alerts_per_1000_tx': round(1000 * (best_p[TE] >= t_cost).mean(), 1),
                      'false_alarms': int(alarms), 'review_cost_usd_per_alert': REVIEW,
                      **{f'at_cost_threshold_{k}': v for k, v in ie_scores(TE, best_p, t_cost).items() if k in ('precision', 'recall')}}
print(ieee['cost_based'])

# A $3 review cost makes the optimiser flag ~22% of all payments: no team could review that.
# Real fraud teams have a fixed review capacity, so report what each alert budget catches.
budget = []
for share in (0.005, 0.01, 0.02, 0.05):
    t = float(np.quantile(best_p[VA], 1 - share))            # threshold fixed on validation days
    flag = best_p[TE] >= t
    budget.append({'alert_budget_pct_of_payments': share * 100,
                   'actual_alert_pct_test': round(100 * flag.mean(), 2),
                   'fraud_caught_pct': round(100 * flag[y[TE] == 1].mean(), 1),
                   'fraud_amount_caught_pct': round(100 * amt[TE][flag & (y[TE] == 1)].sum() / fraud_amt, 1),
                   'precision': round(float(y[TE][flag].mean()), 3)})
ieee['alert_budget'] = budget
display(pd.DataFrame(budget))
imp = pd.Series(best_model.feature_importances_, index=ENG).sort_values(ascending=False).head(15)
ieee['top_features_gain'] = imp.round(4).to_dict(); print(imp)
RESULTS['ieee_cis'] = ieee
display(pd.DataFrame({k: v for k, v in ieee.items() if k not in ('cost_based', 'top_features_gain', 'alert_budget')}).T)
""")

code("""
RESULTS['notes'] = {
  'elliptic_split': 'train steps 1-29, threshold on 30-34, test 35-49 (labelled nodes only)',
  'ieee_split': 'sorted by TransactionDT: 70% train / 10% val / 20% test',
  'gnn_seeds': 5, 'device': DEV, 'run_date': time.strftime('%Y-%m-%d'),
}
json.dump(RESULTS, open(f'{OUT}/real_data_results.json', 'w'), indent=2, default=float)
ell_table.to_csv(f'{OUT}/elliptic_table.csv', index=False)
with zipfile.ZipFile(f'{OUT}/fraudshield_real_results.zip', 'w') as z:
    for f in ['real_data_results.json', 'elliptic_table.csv', 'elliptic_f1_by_step.png']:
        z.write(f'{OUT}/{f}', f)
print('saved: download fraudshield_real_results.zip from the Output panel')
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
nbf.write(nb, "kaggle/fraudshield_real_data.ipynb")
print("written", len(cells), "cells")
