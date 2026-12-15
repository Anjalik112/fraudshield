# Model cards: FraudShield

One card per model. Every number comes from a run in this repo; the file that produced it is named.
"Not for" lines matter as much as the scores: none of these models has been tested on a real bank's traffic.

---

## 1. Transaction fraud: XGBoost, leakage-free (`models/xgb_fraud_realistic.json`)

| | |
|---|---|
| Task | Score a TRANSFER / CASH_OUT before it is approved: fraud or not |
| Data | PaySim (simulated mobile money), 2.77M TRANSFER + CASH_OUT rows |
| Split | By time: train hours 1–449, threshold on 450–549, test once on 550+ |
| Features | 11, only what a bank knows before approving (`realistic_features.py`) |
| Result | PR-AUC 0.994, precision 0.927, recall 0.992 on the test week (`train_model.py`) |
| Threshold | Chosen by cost on validation: missed fraud = its amount, false alarm ≈ Rs 500 |
| Explanations | SHAP per decision (`explain.py`) |

**Known limits.** The test week has 11× the training fraud rate (2.57% vs 0.23%), so precision at a realistic
rate would be about 0.5. PaySim fraud nearly always empties the account, which real fraud does not.
The first model scored PR-AUC 1.000 by reading simulator balance columns (leakage); those features were removed.
**Drift** (`monitoring/drift.py`): over the test week the score distribution is stable (PSI 0.09), but
"hours since the receiver's last payment" shifts hard (PSI 2.9: median gap 18 h → 233 h) because the simulator's
normal traffic thins out at the end. The last day (272 rows) is 100% fraud, a simulator artefact.
**Real data:** the same approach on IEEE-CIS (real card payments, later months) gives PR-AUC 0.548, and a random
split would have reported 0.832. **Operating point:** set by alert budget, not cost alone (a cost-only threshold flags
22% of payments). Reviewing 2% of payments catches 40% of frauds (31% of the fraud amount) at precision 0.75; 1% catches
22% at 0.92. **Not for:** real UPI or card traffic without retraining on it.

## 2. Scam SMS: MuRIL fine-tuned + LLM confirmation (v1 `askulkarni/muril-scam-sms`; v2 `askulkarni/muril-scam-sms-v2`, live on the demo)

| | |
|---|---|
| Task | SMS → scam / promo / normal, plus scam type (11 classes); English, Hinglish, Hindi |
| Base model | `google/muril-base-cased`, 10 epochs, class-weighted loss, Kaggle T4 |
| Training v1 | 2,918 messages: 1,460 real English normal SMS (UCI) + LLM-generated scams, promos, hard negatives |
| Training v2 | v1 + 494 real scam reports from Indian numbers (IMC 2025, rule-labelled, 96% agreement with hand labels) + 400 real genuine UCI SMS; near-copies of test messages removed |
| Calibration | Temperature scaling (v1 T = 0.68, v2 T = 0.73) |
| Routing | v1: LLM checks safe-looking messages with a link/number. v2: LLM confirms every "scam" verdict |

| Test | v1 | v1 + risk rule | v2 | **v2 + LLM confirms** |
|---|---|---|---|---|
| 61 written messages, macro-F1 | 0.941 | 0.955 | 0.876 | – |
| **418 real SMS, macro-F1** | 0.566 | 0.664 | 0.659 | **0.772** |
| Real scams caught | 35% | 70% | 95% | **94%** |
| Real genuine SMS flagged as scam | 7 | 20 | 31 | **15** |

**Known limits.** Confidence is not reliable on real data: both versions are ~98–99% confident when wrong, so the
LLM step, not a confidence threshold, is the safety net. v2 flags genuine Indian service SMS because all real Indian
messages in its training are scams; real genuine Indian SMS are the next training data. Real test labels are mine
(hand-labelled, published in `sms/real/real_sms_labels.csv`).
**Not for:** automatic blocking. It flags; a person or a second check decides.

## 3. Money-laundering alerts: XGBoost + graph features (`models/aml_xgb_graph.json`)

| | |
|---|---|
| Task | Score each bank transfer for laundering |
| Data | IBM AMLworld HI-Small (synthetic), 5.08M transfers; days after 10 Sep dropped (simulator closes schemes there) |
| Split | Train days 1–6, threshold days 7–8, test days 9–10 (862,792 transfers, 956 laundering) |
| Features | 21 transaction + 26 graph features, each computed only from earlier transfers |
| Result | PR-AUC 0.468 (0.051 without graph features), F1 0.472, 347 of the top 500 alerts real |

**Compared with a GNN:** a 2-layer GINE edge classifier that learns its own account features from the transfer graph
(same split, 3 seeds) reached PR-AUC 0.018 ± 0.000, F1 0.046: the hand-built graph features win by a wide margin.
On real Bitcoin data (Elliptic, 5 seeds) XGBoost also beats GraphSAGE (F1 0.765 vs 0.616).
**Known limits.** Synthetic data. Laundering that belongs to no pattern stays nearly invisible (recall 0.04).
**Not for:** standalone filing decisions; it produces alerts for cases (`graph/find_rings.py`).

## 4. Case decision model: calibrated gradient boosting (`agent/decision_model.py`)

| | |
|---|---|
| Task | For a case of alerts: file a SAR or close |
| Inputs | 28 numbers taken only from the investigator's tools: case shape, typologies, model scores, past hit rate, account behaviour |
| Evaluation | All 472 cases, 10 × repeated stratified 5-fold CV, threshold chosen inside training folds |
| Result | Accuracy 0.894 ± 0.009 vs the base-rate rule 0.831; innocent rings 7/9 vs 0/9; laundering lone alerts 54/79 vs 22/79; McNemar p = 4e-5 |
| Calibration | Brier 0.081, ECE 0.031 |

**Known limits.** Only 9 innocent rings exist, so "7/9" has a wide interval. The strongest single signal is
accounts that use more than one currency, which may be a habit of the AMLworld simulator.
**Role:** the model decides, the LLM agent explains with cited evidence, an analyst approves.

## 5. Investigator agent: LangGraph + verifier (`agent/agent.py`)

| | |
|---|---|
| Task | Investigate a case with 6 tools, write a cited report, recommend SAR / monitor / close |
| LLMs | gpt-oss-20b / 120b on Groq (demo); Bedrock gpt-oss and Claude for evaluation (`agent/eval_v3.py`) |
| Guardrails | Max 5 tool calls; a code verifier rejects any cited ID or amount the tools never returned; a SAR waits for analyst approval (LangGraph interrupt) |
| Evaluation v2 | 8 cases: agent 5/8, rule 5/8, one prompt 4/8; 0 invented citations; $0.002 per case |
| Evaluation v3 | 72 cases with 95% intervals and a model comparison: see `reports/eval_v3/comparison.md` |

**Known limits.** On 8 cases the agent matched the rule rather than beating it; that result led to model 4.
**Not for:** filing anything without a person.
