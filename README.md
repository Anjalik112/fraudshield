# FraudShield

AI system against payment fraud and scam messages: a fraud model for transactions, a scam detector for SMS (English + Hinglish), fraud-ring detection, and an AI investigator agent.

**Status:** Phase 1 (transaction fraud model) is done. Phases 2–5 are in progress; see the [roadmap](#roadmap).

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

## Run it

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
2. Scam SMS detector: fine-tuned small multilingual model, English + Hinglish
3. Fraud-ring detection: graph of accounts and money flow
4. AI fraud investigator: LangGraph agent with SQL, model and graph tools that writes case reports
5. FastAPI scoring service, monitoring, and a live demo on [anjalik112.github.io](https://anjalik112.github.io)
