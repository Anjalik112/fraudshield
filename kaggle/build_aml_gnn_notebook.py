"""Builds kaggle/fraudshield_aml_gnn.ipynb (python kaggle/build_aml_gnn_notebook.py)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# FraudShield: a graph neural network for money laundering (AMLworld HI-Small) vs XGBoost

**Before running:** Settings → Accelerator **GPU T4**, Internet **on**. Add Input → the dataset
**IBM Transactions for Anti Money Laundering (AML)** (by Erik Altman; files `HI-Small_Trans.csv`, `HI-Small_Patterns.txt`).
Run All (about 20–30 min). Download `fraudshield_aml_gnn_results.zip` at the end.

**Same protocol as the XGBoost in `graph/train_aml_model.py`:** transfers after 10 Sep dropped (the simulator closes
its schemes there), train 1–6 Sep, threshold on 7–8 Sep, test 9–10 Sep (862,792 transfers, 956 laundering).
XGBoost with 26 hand-built graph features scored **PR-AUC 0.468, F1 0.472** on that test.

**The GNN** learns its own graph features: two GINE layers pass messages along transfers (both directions, with
the transfer's amount, currency, format and time as edge features), then a small network scores each transfer from
[sender embedding, receiver embedding, transfer features]. No account has hand-made features: only what the graph shows.

**One honest difference:** the hand-built XGBoost features use only *earlier* transfers. The GNN scores each split on
a 6-day window of transfers ending on that split's last day (labels hidden), as in the published AMLworld GNN baselines
(Altman et al., 2023; Egressy et al., 2024). So on test days it sees other test-day transfers, never their labels.

**Why a fixed 6-day window:** the GNN adds up each account's transfers. If training used 6 days but testing used all 10,
every account would look busier at test time than anything the model was trained on. Equal windows keep train,
validation and test graphs alike (and the largest graph small enough for a 16 GB T4).
""")

code("""
!pip -q install torch_geometric
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # less GPU memory fragmentation (set before torch starts)
import gc, glob, json, time, zipfile
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GINEConv
from torch.utils.checkpoint import checkpoint
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
OUT = '/kaggle/working'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    assert hits, f'{name} not found: add the IBM AML dataset under Add Input'
    return hits[0]
print('device', DEV, '| torch', torch.__version__)
""")

code("""
t0 = time.time()
d = pd.read_csv(find('HI-Small_Trans.csv'), dtype={'From Bank': str, 'Account': str, 'To Bank': str, 'Account.1': str})
d['ts'] = pd.to_datetime(d['Timestamp'], format='%Y/%m/%d %H:%M')
n0 = len(d)
d = d[d.ts < pd.Timestamp('2022-09-11')].copy()           # same cut as build_aml_features.py
d['src'] = d['From Bank'] + '_' + d['Account']; d['dst'] = d['To Bank'] + '_' + d['Account.1']
d['minute'] = ((d.ts - pd.Timestamp('2022-09-01')).dt.total_seconds() // 60).astype(np.int64)
d = d.sort_values('minute', kind='stable').reset_index(drop=True)
d['day'] = (d.minute // 1440).astype(int)
d['split'] = np.where(d.day <= 5, 'train', np.where(d.day <= 7, 'valid', 'test'))
print(f'kept {len(d):,} of {n0:,} transfers, loaded in {time.time() - t0:.0f}s')
print(d.groupby('split')['Is Laundering'].agg(['size', 'sum']))
""")

code("""
# laundering pattern of each transfer (for recall by pattern), parsed like build_aml_features.py
rows, kind = [], None
for line in open(find('HI-Small_Patterns.txt'), encoding='utf-8').read().splitlines():
    if line.startswith('BEGIN LAUNDERING ATTEMPT'):
        kind = line.split('-', 1)[1].split(':')[0].strip().lower()
    elif line.startswith('END'):
        kind = None
    elif kind and line.strip():
        p = line.split(',')
        rows.append((p[0], p[1] + '_' + p[2], p[3] + '_' + p[4], round(float(p[7]), 2), kind))
pat = pd.DataFrame(rows, columns=['Timestamp', 'src', 'dst', 'amt', 'pattern']).drop_duplicates(['Timestamp', 'src', 'dst', 'amt'])
d['amt'] = d['Amount Paid'].round(2)
d = d.merge(pat, on=['Timestamp', 'src', 'dst', 'amt'], how='left').sort_values('minute', kind='stable').reset_index(drop=True)
d['pattern'] = np.where(d['Is Laundering'] == 1, d['pattern'].fillna('no pattern listed'), '')

# ---- edge features: only what a bank sees on the transfer itself
cur = sorted(d['Payment Currency'].unique()); fmt = sorted(d['Payment Format'].unique())
hour = (d.minute % 1440) / 1440 * 2 * np.pi
E = np.column_stack([
    np.log1p(d['Amount Paid']), np.log1p(d['Amount Received']),
    (d['Payment Currency'] != d['Receiving Currency']).astype(float), (d['From Bank'] != d['To Bank']).astype(float),
    (d.src == d.dst).astype(float), np.sin(hour), np.cos(hour), (d.day % 7) / 6.0,
    pd.get_dummies(d['Payment Format']).reindex(columns=fmt, fill_value=0).to_numpy(float),
    pd.get_dummies(d['Payment Currency']).reindex(columns=cur, fill_value=0).to_numpy(float),
]).astype(np.float32)
mu, sd = E[d.split.values == 'train'].mean(0), E[d.split.values == 'train'].std(0) + 1e-6
E = (E - mu) / sd
nodes = pd.Index(pd.unique(pd.concat([d.src, d.dst])))
s_idx, d_idx = nodes.get_indexer(d.src), nodes.get_indexer(d.dst)
y = d['Is Laundering'].to_numpy()
print(f'{len(nodes):,} accounts, {E.shape[1]} edge features')
""")

code("""
class EdgeGNN(nn.Module):
    def __init__(self, e_dim, h=64, layers=2, p=0.1):
        super().__init__()
        self.node0 = nn.Parameter(torch.zeros(1, h))            # every account starts the same: no hand features
        self.e_in = nn.Linear(e_dim + 1, h)                      # +1: is this the reversed copy of the edge?
        self.convs = nn.ModuleList([GINEConv(nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h)), edge_dim=h)
                                    for _ in range(layers)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(h) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(2 * h + e_dim, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))
        self.p = p

    def embed(self, n_nodes, ei, ea):
        x = self.node0.expand(n_nodes, -1)
        e = self.e_in(ea)
        for conv, bn in zip(self.convs, self.norms):
            # gradient checkpointing: in training, each layer's per-edge messages (millions of rows) are recomputed in
            # the backward pass instead of kept in GPU memory. Same result, about a third of the memory.
            h = checkpoint(conv, x, ei, e, use_reentrant=False) if self.training else conv(x, ei, e)
            x = F.dropout(F.relu(bn(h)), self.p, self.training) + x
        return x

    def score(self, x, s, t, ea_raw):
        return self.head(torch.cat([x[s], x[t], ea_raw], 1)).squeeze(-1)

WINDOW = 6   # days of transfers in every graph (train = days 1-6, so valid and test graphs get the same length)

def graph_window(last_day, n_days=WINDOW):
    # the transfers visible when scoring a split: the n_days up to and including its last day, as directed edges plus
    # reversed copies. Kept in CPU memory; moved to the GPU only while that split is used.
    m = (d.day.values <= last_day) & (d.day.values > last_day - n_days)
    s, t, e = s_idx[m], d_idx[m], E[m]
    ei = torch.tensor(np.vstack([np.r_[s, t], np.r_[t, s]]), dtype=torch.long)
    rev = np.r_[np.zeros(len(s)), np.ones(len(s))][:, None]
    ea = torch.tensor(np.hstack([np.vstack([e, e]), rev]), dtype=torch.float32)
    return ei, ea

last_day = {k: int(d.day[d.split == k].max()) for k in ('train', 'valid', 'test')}
G = {k: graph_window(v) for k, v in last_day.items()}
idx = {k: np.where(d.split.values == k)[0] for k in ('train', 'valid', 'test')}
Et = torch.tensor(E, device=DEV)
print({k: int(v[0].shape[1]) for k, v in G.items()}, f'message edges ({WINDOW}-day windows ending on days', last_day, ')')
""")

code("""
def on_gpu(split):
    return tuple(t.to(DEV, non_blocking=True) for t in G[split])

def predict(model, split, g=None):
    model.eval()
    with torch.no_grad():
        g = g or on_gpu(split)
        x = model.embed(len(nodes), *g)
        del g
        out = []
        for c in np.array_split(idx[split], max(1, len(idx[split]) // 500_000)):
            out.append(torch.sigmoid(model.score(x, torch.tensor(s_idx[c], device=DEV), torch.tensor(d_idx[c], device=DEV), Et[c])).cpu().numpy())
        del x
    torch.cuda.empty_cache()
    return np.concatenate(out)

HIDDEN = 64   # halves automatically (64 -> 32 -> 16) if the T4 runs out of memory

def train_one(seed, epochs=60, neg_per_step=400_000):
    global HIDDEN
    while True:
        try:
            return _train_one(seed, epochs, neg_per_step)
        except torch.cuda.OutOfMemoryError:
            if HIDDEN <= 16:
                raise
        # outside the except block: the failed attempt's traceback (and its GPU tensors) is gone, so memory can be freed
        gc.collect(); torch.cuda.empty_cache()
        HIDDEN //= 2
        print(f'  out of GPU memory: retrying with hidden size {HIDDEN} '
              f'({torch.cuda.memory_allocated() / 2**30:.1f} GiB still allocated)', flush=True)

def _train_one(seed, epochs, neg_per_step):
    torch.manual_seed(seed); np.random.seed(seed)
    model = EdgeGNN(E.shape[1], h=HIDDEN).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    tr = idx['train']; pos = tr[y[tr] == 1]; neg = tr[y[tr] == 0]
    best, best_state, wait = -1, None, 0
    g_tr = on_gpu('train')                                       # the training graph stays on the GPU while training
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        x = model.embed(len(nodes), *g_tr)
        k = min(neg_per_step, len(neg))
        b = np.r_[pos, np.random.choice(neg, k, replace=False)]   # all laundering + a fresh sample of normal transfers
        logits = model.score(x, torch.tensor(s_idx[b], device=DEV), torch.tensor(d_idx[b], device=DEV), Et[b])
        w = torch.tensor(np.where(y[b] == 1, k / len(pos) / 4, 1.0), device=DEV, dtype=torch.float32)   # laundering up-weighted
        loss = F.binary_cross_entropy_with_logits(logits, torch.tensor(y[b], device=DEV, dtype=torch.float32), weight=w)
        loss.backward(); opt.step()
        if ep % 3 == 2 or ep == epochs - 1:
            ap = average_precision_score(y[idx['valid']], predict(model, 'valid'))
            if ap > best:
                best, best_state, wait = ap, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= 5:
                    break
            print(f'  seed {seed} epoch {ep + 1}: loss {loss.item():.4f} valid PR-AUC {ap:.4f}', flush=True)
    model.load_state_dict(best_state)
    return model

def threshold_on_valid(p):
    yv = y[idx['valid']]
    ts = np.unique(np.quantile(p, np.linspace(0.95, 0.99999, 400)))
    return float(ts[int(np.argmax([f1_score(yv, p >= t) for t in ts]))])
""")

code("""
runs, t0 = [], time.time()
for seed in range(3):
    model = train_one(seed)
    pv, pt = predict(model, 'valid'), predict(model, 'test')
    thr = threshold_on_valid(pv)
    yt = y[idx['test']]; flag = pt >= thr; order = np.argsort(-pt)
    r = {'seed': seed, 'PR_AUC': average_precision_score(yt, pt), 'F1': f1_score(yt, flag),
         'precision': precision_score(yt, flag, zero_division=0), 'recall': recall_score(yt, flag),
         'precision_at_500': yt[order[:500]].mean(), 'flagged': int(flag.sum())}
    tp = d.iloc[idx['test']].assign(caught=flag)
    r['recall_by_pattern'] = tp[tp['Is Laundering'] == 1].groupby('pattern').caught.mean().round(2).to_dict()
    r['hidden'] = HIDDEN
    runs.append(r)
    del model; torch.cuda.empty_cache()
    print(f"seed {seed}: PR-AUC {r['PR_AUC']:.3f}  F1 {r['F1']:.3f}  P@500 {r['precision_at_500']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
""")

code("""
summary = {k: f"{np.mean([r[k] for r in runs]):.3f} ± {np.std([r[k] for r in runs]):.3f}"
           for k in ('PR_AUC', 'F1', 'precision', 'recall', 'precision_at_500')}
pats = sorted(set().union(*[r['recall_by_pattern'] for r in runs]))
summary['recall_by_pattern'] = {p: round(float(np.mean([r['recall_by_pattern'].get(p, np.nan) for r in runs])), 2) for p in pats}
table = pd.DataFrame([
    {'model': 'XGBoost, transaction features only', 'PR_AUC': '0.051', 'F1': '0.109', 'P@500': '0.158'},
    {'model': 'XGBoost + 26 hand-built graph features (past only)', 'PR_AUC': '0.468', 'F1': '0.472', 'P@500': '0.694'},
    {'model': f'GNN (GINE, 2 layers), {len(runs)} seeds', 'PR_AUC': summary['PR_AUC'], 'F1': summary['F1'], 'P@500': summary['precision_at_500']},
])
display(table)
print(json.dumps(summary, indent=1))
res = {'protocol': 'drop after 10 Sep; train 1-6 Sep, threshold 7-8 Sep, test 9-10 Sep',
       'test_transfers': int(len(idx['test'])), 'test_laundering': int(y[idx['test']].sum()),
       'gnn': summary, 'gnn_runs': runs, 'xgboost_reference': {'pr_auc': 0.468, 'f1': 0.472, 'precision_at_500': 0.694},
       'run_date': time.strftime('%Y-%m-%d'), 'device': DEV}
json.dump(res, open(f'{OUT}/aml_gnn_results.json', 'w'), indent=2, default=float)
table.to_csv(f'{OUT}/aml_gnn_table.csv', index=False)
with zipfile.ZipFile(f'{OUT}/fraudshield_aml_gnn_results.zip', 'w') as z:
    for f in ['aml_gnn_results.json', 'aml_gnn_table.csv']:
        z.write(f'{OUT}/{f}', f)
print('saved: download fraudshield_aml_gnn_results.zip from the Output panel')
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
nbf.write(nb, "kaggle/fraudshield_aml_gnn.ipynb")
print("written", len(cells), "cells")
