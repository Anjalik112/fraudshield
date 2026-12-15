# Data card: FraudShield

| Dataset | Real or synthetic | Size used | Labels | Used for | Licence / source |
|---|---|---|---|---|---|
| PaySim | Synthetic (simulated from real mobile-money logs) | 6.36M transactions, 2.77M TRANSFER + CASH_OUT | fraud flag | Transaction model | Kaggle `ealaxi/paysim1` |
| IEEE-CIS (Vesta) | **Real** card-not-present e-commerce | 590,540 transactions | chargebacks | Transaction model on real data | Kaggle competition `ieee-fraud-detection` (rules must be accepted) |
| IBM AMLworld HI-Small | Synthetic | 5.08M transfers, 515k accounts | laundering + pattern | Graph model, cases, agent | Kaggle (IBM) |
| Elliptic | **Real** Bitcoin transactions | 203,769 nodes, 234,355 edges | illicit / licit / unknown (77% unknown) | GNN vs XGBoost on real data (5 seeds) | Kaggle `ellipticco/elliptic-data-set` |
| UCI SMS Spam Collection | **Real** English SMS | 1,460 normal messages | ham / spam | SMS training (normal class) | UCI ML Repository |
| LLM-generated SMS | Synthetic (gpt-oss-120b) | ~1,450 messages | scam type / promo / normal | SMS training | made here (`sms/make_training_data.py`) |
| SMS test set v1 | Placeholder, written in Indian SMS style | 61 messages | hand-labelled | SMS evaluation | made here |
| Smishing reports (Agarwal et al., IMC 2025) | **Real** SMS reported by people, pseudo-anonymised | 3,851 Indian (de-duplicated) of 33,869 | hand labels for 298 test messages; rule labels for 494 training scams | real SMS test set + v2 training | GitHub `reportsmishing/Smishing-Dataset-IMC25`, CC BY 4.0 |

## Handling
- **No customer data** is in the repo or the demo. Datasets are downloaded by whoever runs the code; only small
  derived files (models, a 1.8 MB test fixture of synthetic AMLworld cases) are committed.
- **Splits are by time** everywhere, so a model never learns from the future.
- **Leakage found and removed:** PaySim balance columns (gave the label away), AMLworld's final days
  (the simulator closes schemes there), SMS link/OTP formats (a shortcut in generated data).
- **Labels the agent can't see:** AMLworld labels sit in a separate table that only evaluation code reads,
  and a test checks that the agent's tools never touch it.
- **Real SMS test vs training:** every training candidate that is a near-copy of a test message (character 5-gram
  Jaccard ≥ 0.5) is removed; the dataset's tags (`<URL>`, `<PHONE_NUMBER>` …) are mapped the same way in every class.
- **Real SMS from a phone (planned):** phone numbers, names, account numbers, links and amounts are masked on the phone owner's
  laptop before any message is used, and only the masked text is stored.
