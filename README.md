# AML Alert Triage Agent (FraudShield)

![CI](https://github.com/Anjalik112/fraudshield/actions/workflows/ci.yml/badge.svg)

**The main thread: alert → agent → decision → analyst.** A graph model flags suspicious transfers and groups them into
cases. An LLM agent investigates each case with tools and writes a cited report. A calibrated model, not the LLM, makes the
escalate-or-close call, and an analyst approves.

| Step | Result | Read |
|---|---|---|
| Alerts (XGBoost + graph features, simulated AMLworld) | PR-AUC 0.051 → **0.468** | [Phase 3](#phase-3-money-laundering-rings-graph-features--ring-finding) |
| LLM agent deciding on its own (72 cases, AWS Bedrock) | **57% vs the rule's 65%** (p = 0.11): it did not beat a one-line rule | [Larger evaluation](#larger-agent-evaluation-on-aws-bedrock-eval_v3py) |
| Citation verifier on the agent's reports | invented citations **7 → 2** | [Larger evaluation](#larger-agent-evaluation-on-aws-bedrock-eval_v3py) |
| Calibrated decision model on the tools' outputs (no LLM) | **89.4% vs 83.1%** for the rule, 472 cases, McNemar p = 4e-5 | [Decision model](#decision-model-the-agent-finds-a-calibrated-model-decides-decision_modelpy) |
| The same reports from a self-hosted 3B model (QLoRA distillation, vLLM) | served model (vLLM fp8) right on **60%**, the same as the 120B teacher and below the rule's 65%, with no per-call API cost; vLLM **6×** plain-transformers throughput | [Phase 6](#phase-6-distilling-the-investigator-into-a-small-open-model-training) |

**Also worth reading: the scam-SMS detector.** A MuRIL model fine-tuned on LLM-written scams caught only **35%** of the
scams in 418 real SMS (an earlier version had learned the training data's link format instead of the scam). Retraining on
real scam reports reached 95%, and an LLM confirmation step kept **94%** while halving false alarms
([Phase 2](#phase-2-scam-sms-detector-english-hinglish-hindi)).

The rest of this repo is **supporting work** that came first: a transaction-fraud model (PaySim, checked on real IEEE-CIS
card data), the scam-SMS detector above, and a GNN comparison on real Elliptic Bitcoin data. Models
are tested on **real data where it exists** (IEEE-CIS, Elliptic, 418 real SMS) and on simulated data where it doesn't
(PaySim, IBM AMLworld). Every number below comes from a run in this repo.

**Live demo:** [anjalik112.github.io/#lab-fraud](https://anjalik112.github.io/#lab-fraud) · API: [askulkarni/fraudshield-api](https://huggingface.co/spaces/askulkarni/fraudshield-api) · model: [askulkarni/muril-scam-sms](https://huggingface.co/askulkarni/muril-scam-sms) · [model card](docs/MODEL_CARD.md) · [data card](docs/DATA_CARD.md)

```mermaid
flowchart LR
  P[Payment] --> X1[XGBoost<br/>leakage-free, cost threshold, SHAP]
  S[SMS] --> M[MuRIL v2<br/>real scam reports] -->|says scam| L1[gpt-oss-120b confirms]
  T[Bank transfers] --> G[Graph features + XGBoost] --> C[Alerts grouped into cases]
  C --> A[LangGraph agent<br/>6 tools + citation verifier]
  A -->|findings| D[Calibrated decision model] --> H[Analyst approves SAR]
  A -->|cited report| H
```

### Results at a glance

| Part | Simulated / written data | **Real data** |
|---|---|---|
| Transaction fraud (XGBoost) | PaySim PR-AUC 0.994 (after removing leakage that gave 1.000) | **IEEE-CIS card payments: PR-AUC 0.548** on later months (a random split would report 0.832) |
| Scam SMS | 61 written messages: macro-F1 0.941 | **418 real SMS: v1 0.566 (35% of scams caught) → v2 + LLM confirm 0.772 (94% caught, false alarms halved)** |
| Laundering detection | AMLworld: PR-AUC 0.051 → **0.468** with 26 graph features (an end-to-end GNN: 0.018) | **Elliptic Bitcoin (5 seeds): XGBoost F1 0.765 ± 0.009 vs GraphSAGE 0.616 ± 0.012**; all models fall to ~0.02–0.05 after a dark-market shutdown |
| Case decisions (AMLworld, 472 cases) | rule 83.1% vs **decision model on the agent's findings: 89.4%** (McNemar p = 4e-5); innocent rings 7/9 vs 0/9 | – (no public labelled AML cases) |
| LLM agent (AMLworld, 72 cases, AWS Bedrock) | rule 65% vs agent 57% on decisions (p = 0.11); citation verifier: invented citations 7 → 2 | – |
| Distilled 3B model (QLoRA, same 72 cases) | served model (vLLM fp8) 60% correct, teacher 60%, rule 65%; 0 unseen citations shipped; vLLM 6× plain transformers; fp8 weights 3.2 vs 5.8 GB | – |

**What the real data taught**
- Simulations flatter: PaySim 0.994 vs IEEE-CIS 0.548, and a random split hides a 0.28 PR-AUC gap.
- An SMS model trained on LLM-written scams missed 65% of real ones **with 98% confidence**. Real scam reports in
  training fixed recall (35% → 95%), then created a new shortcut (genuine Indian bank SMS flagged), which the LLM
  confirmation step halves.
- On Elliptic the graph neural network lost to XGBoost, as in the original paper. Every model failed after a dark
  market closed: concept drift is why the project monitors drift.

### Production engineering
CI (ruff + 39 tests incl. an LLM regression gate + Docker build and smoke test) · Docker + docker-compose with Prometheus · `/metrics` and JSON
request logs with request IDs · PSI drift check · Locust load test (found `/cases` p50 130 ms → 3 ms) · LLM fallback
chain Groq 20b → 120b → saved report, so the demo never shows a rate-limit error · interview mode on AWS Bedrock
behind a secret code and a daily cap · model and data cards.

## Phase 1: transaction fraud model

### Data
[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1): 6,362,620 mobile-money transactions over 743 hours (about 30 days), 8,213 of them fraud (0.13%). PaySim is **simulated** from real transaction logs, because banks can't publish customer data, and there is no public UPI dataset. The dataset isn't in this repo (470 MB); download it and save it as `data/paysim.csv`.

### What the data showed (`explore_data.py`)
- Fraud is **0.13%** of transactions, so a model that always says "not fraud" is 99.87% accurate. Accuracy is useless here; this project uses PR-AUC, precision and recall.
- Fraud only happens in **TRANSFER** and **CASH_OUT**, so the model uses those 2.77M rows.
- Median fraud amount is **4,41,423** vs **74,685** for normal transactions.
- The existing rule (`isFlaggedFraud`) caught **16 of 8,213** frauds (0.19%).

### How it's built
- **Features use only what a bank knows before approving a payment** (`build_features.py`, `realistic_features.py`).
- **Time-based split:** train on hours 1–449, choose settings on hours 450–549 (validation), test once on hours 550+ (the last week). A random split would let the model see the future.
- **Imbalance:** XGBoost with `scale_pos_weight` (one fraud weighted like ~440 normal rows).
- **Threshold chosen by cost** on validation: a missed fraud costs its amount, a false alarm about Rs 500 (`train_model.py`).
- Compared against a hand-written rule and logistic regression.

### Data leakage: the first model was "perfect", and wrong (`leakage_check.py`)
The first XGBoost scored **PR-AUC 1.000** with 1 false alarm in 83,731 test transactions. Half of its decisions came from `sender_balance_error` (*balance before − amount − balance after*).

| | Balance arithmetic adds up |
|---|---|
| Fraud rows | **98.6%** |
| Normal rows | **6.0%** |

In a real bank the books always add up, so this feature would carry no information. The simulator writes fraud rows differently, which gives the label away. Every feature built from the recorded "balance after" values was removed and the model retrained.

### Results (test week, hours 550+)

| Model | PR-AUC | Precision | Recall |
|---|---|---|---|
| Hand-written rule | 0.033 | 0.050 | 0.308 |
| Logistic regression (leaky features) | 0.937 | 0.330 | 0.981 |
| XGBoost, leaky features | 1.000 | 1.000 | 0.998 |
| **XGBoost, leakage-free (reported)** | **0.994** | **0.927** | **0.992** |

At threshold 0.5 the leakage-free model caught **2,154 of 2,156** frauds with **190** false alarms.

**Reading these numbers honestly**
- The test week has **2.57%** fraud, 11× the training weeks (0.23%), because normal activity drops at the end of the simulation. At a realistic fraud rate there would be ~11× more false alarms for the same frauds caught, which puts precision at roughly **0.5**.
- PaySim's fraud is simpler than real fraud: it almost always moves the whole balance at once.

### Explanations (`explain.py`)
SHAP explains every decision. The model mostly relies on the **share of the balance moved**. From the test week:

- **Caught fraud:** a TRANSFER of Rs 33,32,748, which is 100% of the balance, at 5 am.
- **False alarm:** a genuine TRANSFER moving 101% of the balance at 8 am. A customer emptying their own account looks the same as a fraudster in a single transaction; the customer's own history would be needed to tell them apart.
- **Missed fraud:** Rs 3,99,045 from a balance of Rs 1,03,99,045, only 4%. The fraudster **split the theft** into a 1-crore transaction and a smaller one. The model looks at one transaction at a time, so it can't see this. Features over the sender's recent transactions would.

![SHAP summary](reports/shap_summary.png)


## Phase 2: scam SMS detector (English, Hinglish, Hindi)

Classifies an SMS as **scam / promo / normal** and names the scam type (kyc, prize, job, loan, delivery, bill, investment, account_block, other). Code is in [`sms/`](sms).

### Data
- **Training (2,918 messages):** 1,460 real English messages from the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (normal only), plus messages generated with gpt-oss-120b on Groq for every scam type in English, Hinglish and Hindi, promos, normal messages, and 100 **hard negatives** (genuine messages that look scammy, like a bank's "never share your OTP" warning) (`make_training_data.py`).
- **Test (61 messages):** placeholder messages written in the style of Indian SMS (`test_sms.csv`, `source = synthetic_placeholder`). They are **not real messages**; replacing them with real SMS is the next step for this phase. Anything too similar to a test message is removed from training.

### Error analysis: the model learned the link format, not the scam
The first fine-tuned model scored 0.91 on validation but 0.78 on test and called textbook scams "normal". The generated data had a shortcut (`clean_training_data.py`):

| | Training scams | Test scams |
|---|---|---|
| full `https://` link | 79% | 0% |
| `[OTP]` token | 67% | 0% |
| short link (bit.ly…) | 5% | 45% |

Links in every class were rewritten into random realistic forms, `[OTP]` tails were removed from scams, and 2 scam-like "normal" messages were dropped. Same models, cleaned data:

| | Before cleaning | After cleaning |
|---|---|---|
| TF-IDF baseline (macro-F1) | 0.713 | 0.827 |
| MuRIL fine-tuned (macro-F1) | 0.779 | **0.941** |

### Models compared on the same 61 test messages (`llm_zero_shot.py`)

| | Macro-F1 | Scam recall | Genuine flagged as scam | Latency / message | USD per 1,000 messages |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.827 | 0.935 | 1 | <1 ms | ~0 |
| **MuRIL fine-tuned** (`google/muril-base-cased`, 11 classes) | 0.941 | 0.968 | 0 | 8 ms GPU · 36 ms CPU | 0.0005 |
| gpt-oss-20b, zero-shot | 0.981 | 0.968 | 0 | 676 ms | 0.069 |
| gpt-oss-120b, zero-shot | 1.000 | 1.000 | 0 | 708 ms | 0.132 |

The big LLM is the most accurate here, but MuRIL is ~20× faster on a laptop CPU, ~250× cheaper, and small enough to run on-device so messages never leave the phone. Fine-tuning: 10 epochs, lr 5e-5, class-weighted loss, on a Kaggle T4 (`finetune_muril.py`, `fraudshield_finetune.ipynb`).

### Cascade: MuRIL first, LLM only when needed (`detector.py`, `calibrate.py`, `cascade_eval.py`)
1. **Calibration:** temperature scaling (T = 0.68, fitted on the validation split) cut expected calibration error from 0.124 to 0.019 on validation and from 0.109 to 0.056 on test.
2. **Confidence alone isn't enough:** MuRIL's three test mistakes all had confidence above 0.98, including a missed electricity-disconnection scam. Raising the threshold until they're caught sends 64% of messages to the LLM.
3. **Risk rule:** if MuRIL says normal or promo but the message contains a link or phone number, the LLM checks it.

| Routing | Sent to LLM | Macro-F1 | Scam recall | USD per 1,000 |
|---|---|---|---|---|
| MuRIL only | 0% | 0.941 | 0.968 | 0.0005 |
| Confidence threshold 0.99 | 64% | 1.000 | 1.000 | 0.085 |
| **MuRIL + risk rule** | **2%** | 0.955 | **1.000** | **0.0027** |
| LLM only | 100% | 1.000 | 1.000 | 0.132 |

MuRIL + risk rule catches every scam while sending 2% of messages to the LLM, ~50× cheaper than the LLM alone. The two remaining errors are promo/normal mix-ups. With only 61 placeholder test messages (1 message = 1.6%), these numbers show the method; real SMS are needed to confirm them.

### Real SMS: the 61 written messages were not enough (`make_real_test.py`, `real_sms_eval.py`, `build_train_v2.py`)
**Test set:** 418 real messages. 298 come from [Agarwal et al., IMC 2025](https://github.com/reportsmishing/Smishing-Dataset-IMC25)
(33,869 smishing reports, CC BY 4.0): messages from Indian numbers, Indian brands or Indian languages, de-duplicated and
hand-labelled (`sms/real/real_sms_labels.csv`; 39 unclear messages dropped; 45 of the "reports" were genuine bank or
telecom SMS and kept as normal). 120 are genuine UCI messages not used in training.

| On 418 real SMS | Macro-F1 | Scams caught | Genuine flagged as scam | Sent to the LLM |
|---|---|---|---|---|
| TF-IDF baseline | 0.586 | 51% | 11 | 0% |
| MuRIL v1 (LLM-written training scams) | 0.566 | 35% | 7 | 0% |
| v1 + risk rule (the cascade above) | 0.664 | 70% | 20 | 28% |
| **MuRIL v2** (+ 494 real scam reports, + 400 real genuine SMS) | 0.659 | **95%** | 31 | 0% |
| **v2 + LLM confirms "scam"** | **0.772** | **94%** | **15** | 64%* |

*57% of this test set is scams; in real traffic the LLM only sees the small share MuRIL flags.

- **v1 failed on real scams with 98% confidence.** Real scammers write "Dear Consumer Your Electricity power will be
  disconnected tonight at 9.30pm"; the LLM-written training scams did not (1 of 35 real electricity scams caught).
- **v2 training data:** real reports labelled by rules that agree with the hand labels 96% of the time; every
  candidate that is a near-copy of any test message (character 5-gram Jaccard ≥ 0.5) was removed (3,732 of them).
- **New shortcut:** every real Indian message in v2's training is a scam, so genuine Indian service SMS (FASTag,
  card debits, JioFiber orders) get flagged. The fix in the pipeline: the LLM confirms a "scam" before it is shown,
  which halves false alarms. The data fix is real genuine Indian SMS in training (next step).
- The cascade flipped: with v1 the LLM looked for missed scams; with v2 it protects genuine messages.

### Run Phase 2
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "transformers>=5.20" requests
# .env with GROQ_API_KEY=...
python sms/make_training_data.py     # build training data (Groq + UCI)
python sms/clean_training_data.py    # remove the link/OTP shortcuts
python sms/baseline.py               # TF-IDF baseline
# fine-tune on Kaggle with sms/fraudshield_finetune.ipynb, download to models/muril-scam-sms
python sms/llm_zero_shot.py          # MuRIL vs gpt-oss-120b / 20b
python sms/calibrate.py              # temperature scaling
python sms/cascade_eval.py           # cascade + risk rule
python sms/detector.py "Your KYC expires today, update now: bit.ly/x"
```

## Phase 3: money-laundering rings (graph features + ring finding)

A single transfer of ₹40,000 looks normal. Twelve accounts passing that money around in a circle within a day does not. Phase 3 asks: how much does the shape of the money flow add on top of the transaction itself?

### Why not PaySim for this (`graph/paysim_graph_check.py`)
PaySim has almost no network: only 1,776 of 2.77M senders ever send twice, and none of the 4,272 fraud transfer → cash-out pairs share an account. A graph would have nothing to find, so Phase 3 uses **IBM AMLworld HI-Small** (5.08M bank transfers, 515k accounts, laundering labelled with the pattern it belongs to: fan-in, fan-out, cycle, scatter-gather, …).

### Leakage checks, again
- The last days of the file (after 10 Sep) hold 1,108 transfers, of which 655 are laundering, because the simulator finishes the open laundering schemes there. A model would learn "late date = crime", so those days are dropped.
- Split by time: train on days 1–6, pick the threshold on days 7–8, test on days 9–10.
- Every graph feature for a transfer is computed only from **earlier** transfers, in one time-ordered pass, so the model could run live.

### Features (`graph/build_aml_features.py`)
- 21 transaction features: amount, round amount, hour, weekday, self-transfer, cross-bank, currency change, payment format, currency.
- 26 graph features: degree and distinct neighbours of sender and receiver, activity and distinct counterparties in the last 24h, pass-through ratio (this amount vs money received in the last 24h), minutes since the account last sent/received, repeat pair, reverse edge, a 3-cycle check, how often the account uses ACH, and whether this amount is unusual for the sender.

### Results on the test days (`graph/train_aml_model.py`), 862,792 transfers, 956 laundering

| Model | PR-AUC | F1 | Precision | Recall | Precision@500 |
|---|---|---|---|---|---|
| XGBoost, transaction features only | 0.051 | 0.109 | 0.076 | 0.188 | 0.158 |
| XGBoost + 18 graph features (first version) | 0.267 | 0.335 | 0.311 | 0.362 | 0.434 |
| **XGBoost + 26 graph features** | **0.468** | **0.472** | **0.544** | **0.417** | **0.694** |

Graph features raise PR-AUC 9× (0.051 → 0.468). The second round added who the money goes to in the last 24h (distinct counterparties), time since the account last sent, and how unusual the amount and payment format are for that account. Of the top 500 alerts, 347 are real laundering.

Recall by pattern, transaction-only → with graph: fan-out 0.31 → 0.85, scatter-gather 0.33 → 0.78, gather-scatter 0.20 → 0.73, fan-in 0.35 → 0.67, cycle 0.31 → 0.64, bipartite 0.23 → 0.55. Laundering transfers that the dataset doesn't assign to any pattern stay hard (0.04): they look like normal payments. For context, published graph neural networks reach F1 ≈ 0.6–0.7 on this dataset, but only with extra machinery (reverse message passing, ego IDs, port numbers). A plain end-to-end GNN did not get close: see *GNN vs hand-built graph features* below.

### From alerts to cases (`graph/find_rings.py`)
An analyst can't work hundreds of separate alerts. The flagged transfers are joined into a graph and each connected group of accounts becomes one case.
- The 733 flagged transfers form 90 cases of 2+ transfers (351 transfers) plus 382 lone alerts; 81 of the 90 cases are mostly laundering.
- **Flagged transfers inside a case are 91% laundering; lone alerts only 21%.** Being part of a group is itself strong evidence, so cases should be reviewed first.
- 129 of the 174 laundering attempts active on the test days (74%) had at least half of their transfers flagged, including 19 of 20 fan-outs and 18 of 22 cycles.
- The biggest case: 20 accounts, 22 transfers over 39 hours, all laundering, a cycle (`reports/aml_rings_top.txt`).

### Run Phase 3
```bash
pip install networkx pyarrow
# download HI-Small_Trans.csv and HI-Small_Patterns.txt from Kaggle (IBM AML) into data/aml/
python graph/paysim_graph_check.py   # why PaySim has no network
python graph/build_aml_features.py   # ~13 min, needs ~6 GB free RAM -> data/aml/features.parquet
python graph/train_aml_model.py      # txn-only vs txn+graph -> reports/aml_results.json
python graph/find_rings.py           # cases -> reports/aml_rings.json, reports/aml_rings_top.txt
```

## Phase 4: AI fraud investigator (LangGraph agent)

The Phase 3 model leaves an analyst with cases to review. Phase 4 is an LLM agent that investigates a case with tools and writes a case report with a decision: **file a suspicious activity report (SAR), monitor, or close**. Code is in [`agent/`](agent).

### How it works
- **Case database** (`build_case_db.py`): one DuckDB file with the 9–10 Sep alerts grouped into 472 cases (90 rings, 382 lone alerts) and 610k transfers around them. The labels sit in a separate table that only the evaluation reads.
- **6 tools** (`tools.py`), plain Python over SQL, each returning compact JSON:

| Tool | What it answers |
|---|---|
| `get_case` | which transfers and accounts are in the case |
| `alert_statistics` | how often past alerts like this (7–8 Sep, before the test days) turned out to be laundering |
| `account_history` | is this an ordinary, long-running account or a pass-through account? |
| `expand_network` | who the account deals with, and are they flagged or in other cases? |
| `explain_transfer` | why the model flagged a transfer (XGBoost feature contributions) |
| `match_typology` | does the money flow form fan-in, fan-out, a cycle, scatter-gather, pass-through? |

- **Agent graph** (`agent.py`, LangGraph, gpt-oss on Groq):
  `investigate ⇄ tools` (at most 5 tool calls) → `write_report` → `verify` → (once, if needed) `write_report` → `analyst_approval`.
- **Verifier, in code, not another LLM:** every transaction, account, case and amount the report cites must appear in what the tools returned to the model. A report that cites something the agent never saw goes back once with the list of problems. In tests it catches invented transactions and amounts; dates and rounded estimates ("over 100,000") are allowed.
- **Human in the loop:** a SAR is never filed automatically. The graph pauses (LangGraph `interrupt`) until an analyst approves.
- **Fits a free API tier:** tool results are cut to compact one-line-per-transfer text (~1,800 characters), and the client waits on Groq rate limits instead of failing.

Example (`python agent/agent.py C003`): the agent went to the hub account that 9 accounts paid into within 25 hours, checked its history, network and the model's reasons, filed a SAR (correct), and listed what could make it legitimate. 8 LLM calls, about $0.009.

### Evaluation (`eval_agent.py`)
Same cases for three investigators, scored against the dataset labels (a case is laundering if most of its flagged transfers are):
- **rule:** no LLM, file a SAR when past alerts like this were laundering 50%+ of the time, else close
- **one-prompt baseline:** one LLM call with a fixed bundle of tool outputs pasted in
- **agent:** chooses its own tool calls, then the verifier

**Version 1 (no base rates):** the LLMs hedged. 12 of 17 decisions were "monitor", and the agent was right on 2 of 8 cases. Without knowing how reliable an alert type is, the model couldn't commit.

**Version 2 (with `alert_statistics` and a decision rubric)**, gpt-oss-20b, 8 balanced cases (2 per group):

| | Rule (no LLM) | One-prompt baseline | Agent |
|---|---|---|---|
| Correct decisions | 5 / 8 | 4 / 8 | 5 / 8 |
| Laundering rings caught | 2 / 2 | 1 / 2 | 2 / 2 |
| Laundering lone alerts caught | 1 / 2 | 1 / 2 | 1 / 2 |
| Innocent rings closed | 0 / 2 | 0 / 2 | 0 / 2 |
| Innocent lone alerts closed | 2 / 2 | 2 / 2 | 2 / 2 |
| Reports citing something never seen | – | 0 | 0 |
| Cost per case | 0 | $0.001 | $0.002 |

**What this shows**
- **The agent's decisions matched the simple rule on all 8 cases.** Once it had the base rate, it anchored on it. On the two innocent rings it even listed the right counter-evidence ("long, steady history, many unflagged counterparties") and still filed a SAR. On all 472 cases the rule alone is 83% correct, failing exactly where judgement is needed: innocent rings (0 of 9) and laundering lone alerts (28%).
- **What the agent does add is the investigation itself:** a readable report with cited transactions, the pattern, arguments against, and next steps, at $0.002 per case with zero invented citations after verification. That is the part an analyst spends time on.
- **Limits:** 8 cases is a small sample (each agent case uses ~20k tokens and Groq's free tier allows 200k a day), and the data is synthetic, so there is no customer information (KYC, business type) that a real investigator would use to clear an innocent ring.
- **Next:** give the decision to a calibrated model that combines the base rate with the agent's findings (e.g. "long history", "no pass-through") as features, and keep the LLM for investigation and the report.

### Decision model: the agent finds, a calibrated model decides (`decision_model.py`)
The agent anchored on the base rate, so its decisions could not beat the rule. Its tools' findings (case shape,
typologies, model scores, base rate, account behaviour: 28 numbers, no labels) now feed a calibrated gradient-boosting
model. 10× repeated stratified 5-fold cross-validation over all 472 cases, threshold chosen inside training folds:

| | Rule | Decision model |
|---|---|---|
| Correct decisions | 83.1% | **89.4% ± 0.9%** |
| Innocent rings closed | 0 / 9 | **7 / 9** |
| Laundering lone alerts caught | 22 / 79 | **54 / 79** |
| Laundering rings caught | 81 / 81 | 80 / 81 |
| Calibration (ECE) | – | 0.031 |

McNemar test on the same cases: model right where the rule is wrong 51 times, the reverse 17 times (p = 4e-5).
Only 9 innocent rings exist, so that row is a small sample. The strongest signal is accounts using more than one
currency, which may be a habit of the simulator. The live API shows each case's held-out probability.

### Larger agent evaluation on AWS Bedrock (`eval_v3.py`)
The 8-case result above was too small to trust, so I re-ran the three investigators on **72 cases** with gpt-oss-120b
on AWS Bedrock. The cases are stratified: 21 laundering rings, 9 innocent rings (all of them), 21 laundering lone alerts
and 21 innocent lone alerts. This oversamples the hard groups, so the rule scores lower here than on all 472 cases. 95%
Wilson intervals; McNemar on the same cases; results in [`reports/eval_v3/`](reports/eval_v3); total cost $0.27.

| | Rule (no LLM) | One-prompt baseline | Agent (tools + verifier) |
|---|---|---|---|
| Correct decisions | **47 / 72 (65%, 54–75%)** | 43 / 72 (60%, 48–70%) | 41 / 72 (57%, 45–68%) |
| Laundering rings caught | 21 / 21 | 21 / 21 | 21 / 21 |
| Innocent rings closed | 0 / 9 | 1 / 9 | 1 / 9 |
| Laundering lone alerts caught | 6 / 21 | 0 / 21 | 1 / 21 |
| Innocent lone alerts closed | 20 / 21 | 21 / 21 | 18 / 21 |
| Reports citing something never seen (first draft → final) | – | 3 → 3 | **7 → 2** |
| Citations per report | – | 5.7 | 7.8 |
| Cost and time per case | 0 | $0.0011, 13 s | $0.0026, 29 s |

**What this shows**
- **The LLM investigators did not beat the one-line rule on decisions.** The rule was right on 8 cases where the
  agent was wrong, and the agent on 2 where the rule was wrong (McNemar p = 0.11). The difference is not significant,
  but there is no sign of the agent doing better. Baseline vs agent: 4 vs 2, p = 0.69.
- **Both LLMs fail in the same places as before:** they catch every ring, call almost every ring laundering (1 of 9
  innocent rings closed), and miss nearly every laundering lone alert (0 and 1 of 21, against the rule's 6).
- **The verifier does its job:** 7 of the agent's first drafts cited a transaction or amount the agent never saw; after
  one round of feedback, 2 still did. That is 71% fewer. The one-prompt baseline has no verifier loop and kept its 3.
- **So the design stands:** the LLM writes the investigation (cited evidence, pattern, counter-arguments), and the
  calibrated decision model above makes the call (89.4% vs the rule's 83.1% on all 472 cases).
- **Limits:** 72 cases and synthetic data (no KYC); one model (gpt-oss-120b); 9 innocent rings is all the dataset has.

### Run Phase 4
```bash
pip install duckdb==1.5.6 langgraph==1.2.25 networkx pytest
# .env with GROQ_API_KEY=...
python agent/build_case_db.py          # after Phase 3 -> data/aml/cases.duckdb
python -m pytest agent -q              # tools, verifier and agent flow (fake LLM, no API calls)
python agent/agent.py C003             # investigate one case; add --approve to sign off a SAR
python agent/eval_agent.py --n 8       # rule vs one-prompt baseline vs agent (resumable)
# LLM_MODEL=openai/gpt-oss-20b selects the smaller model
```

## Phase 5: API and live demo

A FastAPI service on a free Hugging Face Space ([`space/`](space)), and a lab on my portfolio that calls it.

| Endpoint | What it does |
|---|---|
| `POST /sms` | MuRIL scores the message (~25 ms on CPU). With v2, a "scam" verdict is confirmed by `gpt-oss-120b`; with v1, safe-looking messages with a link or number are checked (`SMS_ROUTING`) |
| `GET /cases`, `GET /case/{id}` | a laundering case from the Phase 3 model: transfers, past hit rate, money-flow shapes, a saved agent report and the dataset's label, all without an LLM |
| `POST /investigate`, `GET /job/{id}` | runs the Phase 4 agent (`gpt-oss-20b`) in a background thread; the page polls every 2 s and shows each tool call as it happens |
| `GET /health` | what is loaded, and how much of today's LLM budget is used |
| `GET /metrics` | Prometheus metrics: requests, latency, agent runs by provider and outcome, fallbacks, quota |

Design choices for a free tier:
- **Budget caps:** 25 live investigations and 200 SMS LLM checks a day; a case investigated once is replayed for the rest of the day; 9 saved reports still work when the cap is reached.
- **One DuckDB connection, one lock:** request threads and agent threads share the 39 MB case database read-only.
- **The model is loaded in the background**, so the API answers `/health` and the cases while MuRIL (950 MB, [askulkarni/muril-scam-sms](https://huggingface.co/askulkarni/muril-scam-sms)) downloads.
- **Never an error page:** Groq gpt-oss-20b → gpt-oss-120b → the saved real report for the case, each result labelled with who answered.
- **Interview mode:** with a secret code (a Space secret), one investigation runs on AWS Bedrock, capped per day; without it Bedrock is never called.
- **Same code as the repo:** `space/agent/` and `space/sms/` are copies of `agent/` and `sms/`; the Space only adds `fraud_api.py` and `app.py`.

Run locally:
```bash
cd space
pip install -r requirements.txt fastapi uvicorn
# copy data/aml/cases.duckdb into space/data/aml/ and set GROQ_API_KEY
uvicorn fraud_api:app --port 7860      # docs at http://localhost:7860/docs
```

## Phase 6: distilling the investigator into a small open model (`training/`)
Can a 3B model I host myself write the reports instead of a 120B model behind an API? The teacher (gpt-oss-120b on
AWS Bedrock) wrote 400 reports on training cases; a report was kept only if it was valid JSON, reached the right
decision and cited nothing the tools never returned ($0.47 in total). **Qwen2.5-3B-Instruct** was fine-tuned on them
with **QLoRA** (4-bit NF4 base, LoRA r = 16 on every linear layer, loss on the report only) on one free Kaggle T4
in 150 minutes. Scored on the same **72 held-out cases** as the Bedrock evaluation; full table in
[`reports/finetune/summary.md`](reports/finetune/summary.md).

| | Correct decisions | Same decision as the teacher | Reports citing something never seen |
|---|---|---|---|
| Qwen2.5-3B, not fine-tuned | 43/72 (60%) | 31% | 10 |
| Fine-tuned, 1,000-token limit | 40/72 (56%) | 79% | 12 (+4 cut off mid-JSON) |
| Fine-tuned, 1,500 tokens + citation check + one rewrite | **45/72 (62%)** | 83% | 12 |
| ... + unverified amounts and IDs replaced | 45/72 (62%) | 83% | **0** |
| **Served: vLLM fp8, same check, rewrite and replacement** | **43/72 (60%)** | 83% | **0** |
| Teacher, gpt-oss-120b, same prompt | 43/72 (60%) | – | 3 |
| Rule (no LLM) | 47/72 (65%) | 85% | – |

**What this shows**
- **The served model is as accurate as the teacher, at no per-call API cost** (43/72 each; the teacher's training
  reports cost $0.47 once), and neither beats the rule. The base model escalated 65 of 72 cases; fine-tuning taught it
  the teacher's decisions (same call on 83% of cases). That is agreement, not accuracy: the one-line rule agrees with
  the teacher on 85% too.
- **It copied the teacher's habit of citing exact amounts, but not its accuracy.** About half of the wrong amounts are
  sums of 2–3 real amounts: the model adds figures up instead of quoting them. One rewrite with the list of problems
  fixed only 3 of 15 reports, so at 3B **self-correction is not enough**.
- **The last line of defence is code:** `agent.redact_unverified` replaces every amount or ID the checker cannot find
  in the case data with "[amount not verified]". 21 replacements in 12 reports, no decision changed, 0 unseen citations shipped.

### Serving with vLLM (`training/serve_vllm.ipynb`)
| One free T4, vLLM 0.35 | Correct | All 72 reports | One report | Weights in memory |
|---|---|---|---|---|
| transformers, 4-bit, batches of 4 | 45/72 | 40 min | – | – |
| vLLM, fp16 | 44/72 | 6.8 min | 35 s | 5.8 GB |
| **vLLM, fp8 weights** | 43/72 | **6.2 min** | **25 s** | **3.2 GB** |

- **About 6× the throughput** of plain transformers in batches of 4 (40 min → 6.2 min for 72 reports): that is vLLM's
  gain, not fp8's. fp8 (quantized while loading, weight-only on the T4) against fp16 mainly saves memory: weights 44%
  smaller, about 10% more throughput for the batch (171 vs 155 tokens/s), a single report 1.7× faster, accuracy within
  one case (43 vs 44). One report still takes 25–35 s because
  reports are ~1,000 tokens.
- **The first merge silently broke the model.** Merging the adapter into the original fp16 weights gave a model that
  wrote in the fine-tuned style but matched the trained model's decisions on only **46%** of cases, escalating nearly
  every lone alert, while its accuracy (61%) looked fine. A QLoRA adapter is trained on the 4-bit base, so it only fits
  those weights. Merging into the dequantized 4-bit base fixed it: **99%** the same decisions (fp8: 97%).

### LLM regression gate in CI (`training/regression_gate.py`)
CI has no GPU, so it scores the deployed setup's saved answers (vLLM fp8) on the 72 cases and fails the build if correct
decisions drop below 41, invalid JSON rises above 2, any shipped report cites something unseen, or decisions match the
trained model on fewer than 90% of cases. The last check exists because of the broken merge: **accuracy alone would have
let it ship**. `tests/test_llm_regression.py` checks that the gate passes the deployed model and fails a broken merge and
cut-off reports. A new model or prompt is tried with `python training/regression_gate.py --freeze <answers file>`.

### Using the distilled model in the agent
The agent can use the self-hosted model instead of an API. `LLM_PROVIDER=local` sends requests to any
OpenAI-compatible server (vLLM's by default, `LOCAL_LLM_URL`, no key, $0), and `agent.distilled_report` runs the path that
was evaluated: the one-prompt bundle the model was trained on (checked identical to `training/build_dataset.py`), the
citation check, one rewrite, then replacement of anything still unverified. The 3B model writes reports from that bundle;
it was not trained for the tool-calling agent, so the LangGraph investigator stays on the larger hosted models.
```bash
# on a GPU machine (e.g. a Kaggle T4), with the model merged as in training/serve_vllm.ipynb:
vllm serve /tmp/merged --served-model-name fraudshield-3b --dtype half --quantization fp8 --max-model-len 6144
# then, with LOCAL_LLM_URL pointing at that server (default http://localhost:8000/v1):
LLM_PROVIDER=local python agent/agent.py C003 --distilled
python agent/eval_v3.py --provider local --methods distilled      # the 72-case evaluation against the server
```
The public demo stays on free hosted models: keeping a GPU running for it would cost money every hour.
`agent/test_distilled.py` covers the path with a scripted model (clean draft, invented values, cut-off JSON).

**Limits:** 72 cases of simulated data; one teacher and one student; the teacher saw the correct decision while
writing training reports (reports that named it were thrown away); no innocent rings in the training set.

### Run Phase 6
```bash
python training/build_dataset.py          # training and held-out cases (no overlap)
python training/make_reports.py           # teacher reports on AWS Bedrock (.env with AWS_BEARER_TOKEN_BEDROCK)
# Kaggle T4, in order: training/finetune_qlora.ipynb, training/verify_loop.ipynb, training/serve_vllm.ipynb
python training/score_preds.py            # -> reports/finetune/summary.md
python training/regression_gate.py        # the CI gate
```

## Real-data checks (`kaggle/fraudshield_real_data.ipynb`, Kaggle T4)
Every split is by time.

**IEEE-CIS** (590,540 real card-not-present transactions, chargeback labels; train 70% / threshold 10% / test 20% in time order)

| | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|
| XGBoost, raw columns | **0.548** | 0.906 | 0.558 | 0.488 |
| + card-holder history and time features (past only) | 0.546 | 0.904 | 0.655 | 0.450 |
| same model, random split (optimistic) | 0.832 | 0.969 | 0.846 | 0.729 |

A random split overstates PR-AUC by 0.28. A threshold chosen only on cost ($3 to review an alert vs the fraud amount)
flags 22% of all payments at 13% precision: no fraud team could staff that. So the threshold is set by **alert budget**,
the share of payments the team can review (threshold picked on the validation months, measured on the test months):

| Payments sent for review | Frauds caught | Fraud amount caught | Precision |
|---|---|---|---|
| 0.5% | 11.7% | 6.7% | 0.94 |
| 1% | 22.3% | 13.4% | 0.92 |
| **2%** | **39.8%** | **30.6%** | **0.75** |
| 5% | 60.9% | 59.6% | 0.37 |

At a 2% budget the model catches 40% of frauds and 3 of every 4 alerts are real.

**Elliptic** (203,769 real Bitcoin transactions; train steps 1–29, threshold 30–34, test 35–49; every row 5 seeds, mean ± std)

| | PR-AUC | Illicit F1 | F1 steps 35–42 | F1 after the dark-market shutdown (43–49) |
|---|---|---|---|---|
| **XGBoost, transaction features** | **0.780 ± 0.001** | **0.765 ± 0.009** | 0.849 | 0.025 |
| XGBoost, all features | 0.782 ± 0.006 | 0.632 ± 0.049 | 0.759 | 0.016 |
| GraphSAGE, transaction features | 0.489 ± 0.018 | 0.504 ± 0.030 | 0.502 | 0.037 |
| GraphSAGE, all features | 0.582 ± 0.025 | 0.616 ± 0.012 | 0.629 | 0.049 |
| XGBoost + GraphSAGE embeddings | 0.609 ± 0.018 | 0.611 ± 0.017 | 0.638 | 0.037 |

The GNN loses to XGBoost here, as in the original Elliptic paper, and the gap holds across seeds. Every model collapses
after a dark market shut down at step 43: the illicit behaviour changed, which is why the project monitors drift.

![Elliptic F1 by time step](reports/fraudshield_real_results/elliptic_f1_by_step.png)

**GNN vs hand-built graph features on AMLworld** (`kaggle/fraudshield_aml_gnn.ipynb`; same split as the 0.468 XGBoost:
test 9–10 Sep, 862,792 transfers, 956 laundering, i.e. 0.11%)

| | PR-AUC | F1 | Precision in top 500 |
|---|---|---|---|
| XGBoost, transaction features only | 0.051 | 0.109 | 0.158 |
| **XGBoost + 26 hand-built graph features (past only)** | **0.468** | **0.472** | **0.694** |
| GNN (2 GINE layers, learns its own account features; 3 seeds) | 0.018 ± 0.000 | 0.046 ± 0.009 | 0.057 ± 0.012 |

The GNN passes messages along 6.5 M transfer edges with amount, currency, format and time as edge features, scoring each
transfer from its two accounts' embeddings; every split is scored on a 6-day window so train and test graphs look alike.
It is about 16× better than random on PR-AUC but 26× worse than the hand-built features, and no laundering pattern gets
above 12% recall. Published AMLworld GNNs close this gap with reverse message passing, ego IDs and port numbers; the
features here already encode that structure (fan-in/out counts, pass-through ratios, cycle hints). Engineering note: the
first run ran out of GPU memory on the 16 GB T4; gradient checkpointing and keeping graphs off the GPU until used fixed it.


## Production engineering
- **CI** (`.github/workflows/ci.yml`): ruff, 39 tests on a 1.8 MB fixture database with a fake LLM, the LLM regression
  gate on the distilled model's saved answers ([Phase 6](#llm-regression-gate-in-ci-trainingregression_gatepy)), Docker build and smoke test.
- **Docker** (`Dockerfile`, `docker-compose.yml`): the API plus Prometheus scraping `/metrics`.
- **Drift** (`monitoring/drift.py`): PSI per feature and on the model score. PaySim test week: score PSI 0.09 (stable), but
  "hours since the receiver's last payment" PSI 2.9 (median 18 h → 233 h as simulated traffic thins); the last day is 100% fraud.
  ![drift](reports/drift_by_day.png)
- **Load test** (`monitoring/locustfile.py`): never spends LLM quota; it found `/cases` rebuilding the same list on
  every request (p50 130 ms → 3 ms after caching).

## Run Phase 1

```bash
python -m venv venv && venv\Scripts\activate      # Python 3.11–3.13
pip install -r requirements.txt
# put the PaySim CSV at data/paysim.csv
python explore_data.py      # 1. look at the data
python build_features.py    # 2. features + time split -> data/train.parquet, data/test.parquet
python train_model.py       # 3. rule vs logistic regression vs XGBoost (first, leaky version)
python leakage_check.py     # 4. find the leakage, retrain leakage-free -> models/xgb_fraud_realistic.json
python explain.py           # 5. SHAP -> reports/
```

## Roadmap
1. ✅ Transaction fraud model with leakage check and SHAP; ✅ checked on real card data (IEEE-CIS)
2. ✅ Scam SMS detector, MuRIL + LLM cascade; ✅ real-SMS test set; ✅ v2 with real scam reports, live on the demo. Next: real genuine Indian SMS in training (v3)
3. ✅ Money-laundering rings with graph features and cases; ✅ GraphSAGE vs XGBoost on real Bitcoin data (Elliptic, 5 seeds); ✅ end-to-end GNN on AMLworld (hand-built features win). Next: reverse message passing and ego IDs for the GNN
4. ✅ LangGraph investigator with citation verifier and analyst approval; ✅ calibrated decision model (89.4% vs 83.1%); ✅ 72-case comparison on AWS Bedrock (the agent did not beat the rule on decisions; its verifier cut invented citations 7 → 2)
5. ✅ Live API and demo with fallbacks, interview mode, metrics; ✅ CI, Docker, drift and load tests
6. ✅ QLoRA distillation of the investigator into Qwen2.5-3B; ✅ citation check, rewrite and replacement; ✅ vLLM serving, fp16 vs fp8; ✅ LLM regression gate in CI; ✅ `LLM_PROVIDER=local` + `--distilled` to use it in the agent
