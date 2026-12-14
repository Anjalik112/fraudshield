# Real SMS sources

- `real_sms_labels.csv`: 337 messages sampled from Agarwal, Papasavva, Suarez-Tangil and Vasek,
  "Fishing for Smishing: Understanding SMS Phishing Infrastructure and Strategies by Mining Public User
  Reports", IMC 2025. Dataset: https://github.com/reportsmishing/Smishing-Dataset-IMC25 (CC BY 4.0).
  Filter: Indian numbers, Indian brands or Indian languages; de-duplicated; stratified by the dataset's
  scam_type. Columns `my_label` / `my_type` are the hand labels used for testing (U = unclear, dropped).
- `uci_ham_unseen.csv`: 120 genuine messages from the UCI SMS Spam Collection that are not in training.
