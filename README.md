# FraudShield

AI system against payment fraud and scam messages: a fraud model for transactions, a scam detector for SMS (English + Hinglish), fraud-ring detection, and an AI investigator agent.

**Status:** Phase 1 (transaction fraud model) and Phase 2 (scam SMS detector) are done. Phases 3–5 are in progress; see the [roadmap](#roadmap).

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

Recall by pattern, transaction-only → with graph: fan-out 0.31 → 0.85, scatter-gather 0.33 → 0.78, gather-scatter 0.20 → 0.73, fan-in 0.35 → 0.67, cycle 0.31 → 0.64, bipartite 0.23 → 0.55. Laundering transfers that the dataset doesn't assign to any pattern stay hard (0.04): they look like normal payments. For context, published graph neural networks reach F1 ≈ 0.6–0.7 on this dataset; a GNN is the natural next step.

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
1. ✅ Transaction fraud model with leakage check and SHAP
2. ✅ Scam SMS detector: fine-tuned MuRIL (English, Hinglish, Hindi), LLM cascade with calibration and a risk rule. Next: a test set of real SMS
3. ✅ Money-laundering rings: graph features (PR-AUC 0.05 → 0.47) and alerts grouped into cases (91% precision inside cases). Next: a GNN
4. AI fraud investigator: LangGraph agent with SQL, model and graph tools that writes case reports
5. FastAPI scoring service, monitoring, and a live demo on [anjalik112.github.io](https://anjalik112.github.io)
