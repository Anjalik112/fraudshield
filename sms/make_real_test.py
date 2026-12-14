"""Build sms/test_sms_real.csv: a test set of REAL SMS, replacing the 61 written placeholder messages.

Sources (both public, both real messages):
1. Agarwal et al., "Fishing for Smishing", IMC 2025 (CC BY 4.0): 33,869 SMS that people reported as
   smishing, pseudo-anonymised. https://github.com/reportsmishing/Smishing-Dataset-IMC25
   Taken: messages from Indian numbers, Indian brands (SBI, HDFC, Paytm, Airtel, ...) or Indian languages,
   de-duplicated, then a stratified sample of 337 labelled by hand (sms/real_sms_labels.csv):
   scam / promo / normal + scam type, or U (unclear, dropped). User reports are noisy: 45 of the
   reported messages are genuine (OTPs, debit alerts, order updates) and are kept as "normal".
2. UCI SMS Spam Collection: 120 genuine ("ham") messages that are NOT in the training data.

The IMC dataset replaced personal details with tags. They are mapped to the conventions the model was
trained with, the same way for every class (so a tag never hints at the label):
  <PHONE_NUMBER> -> [NUMBER]      <URL> -> shortener/code (the reported shortener if known, else a neutral domain)
  <DATE_TIME> -> 12/05            account/card/licence-like numbers -> XXXX1234
  <NAMED_ENTITY>, <NRP> -> Customer    <LOCATION> -> Delhi    <EMAIL_ADDRESS> -> claims@mail.com
Run from the project folder:  python sms/make_real_test.py   (sources: sms/real/real_sms_labels.csv, sms/real/uci_ham_unseen.csv)
"""
import random
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "real"
OUT = HERE / "test_sms_real.csv"
random.seed(7)
CODE = "abcdefghijkmnpqrstuvwxyz23456789"


def code(k=6):
    return "".join(random.choices(CODE, k=k))


def detag(text, shortener=None):
    t = str(text)
    t = re.sub(r"<URL>", lambda m: f"{shortener}/{code()}" if isinstance(shortener, str) and shortener else f"www.{code(7)}.com/{code(4)}", t)
    t = t.replace("<PHONE_NUMBER>", "[NUMBER]").replace("<DATE_TIME>", "12/05")
    t = re.sub(r"<(US_BANK_NUMBER|US_DRIVER_LICENSE|CREDIT_CARD|US_PASSPORT|US_SSN|UK_NHS|MEDICAL_LICENSE|IP_ADDRESS)>", "XXXX1234", t)
    t = re.sub(r"<(NAMED_ENTITY|NRP)>", "Customer", t).replace("<LOCATION>", "Delhi").replace("<EMAIL_ADDRESS>", "claims@mail.com")
    return re.sub(r"\s+", " ", t).strip()


def main():
    lab = pd.read_csv(SRC / "real_sms_labels.csv")
    lab = lab[lab.my_label != "U"]
    lang = lab.language.str.lower().map(lambda x: "hindi" if x == "hindi" else "english" if x == "english" else x)
    real = pd.DataFrame({"text": [detag(t, s) for t, s in zip(lab.text, lab.url_shortener)],
                         "label": lab.my_label, "scam_type": lab.my_type.fillna(""), "language": lang,
                         "source": "imc2025_smishing_reports", "had_tags": lab.text.str.contains("<[A-Z_]+>", regex=True)})
    ham = pd.read_csv(SRC / "uci_ham_unseen.csv")
    uci = pd.DataFrame({"text": ham.text, "label": "normal", "scam_type": "", "language": "english",
                        "source": "uci_ham_not_in_training", "had_tags": False})
    test = pd.concat([real, uci], ignore_index=True)
    train = pd.read_csv(HERE / "train_sms.csv", encoding="utf-8-sig")
    norm = lambda x: re.sub(r"\W+", " ", str(x).lower()).strip()  # noqa: E731
    overlap = test.text.map(norm).isin(set(train.text.map(norm)))
    if overlap.any():
        print(f"dropping {overlap.sum()} messages that also appear in training")
        test = test[~overlap]
    test.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{OUT.name}: {len(test)} real messages", test.label.value_counts().to_dict(),
          "| by source", test.source.value_counts().to_dict())
    print("scam types:", test[test.label == "scam"].scam_type.value_counts().to_dict())


if __name__ == "__main__":
    sys.exit(main())
