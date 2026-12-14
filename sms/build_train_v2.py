"""Training set v2: the original training data plus REAL scam reports, kept apart from the real test set.

Why: on 418 real SMS the models trained only on LLM-written scams lose a lot (TF-IDF macro-F1 0.83 -> 0.59;
real electricity-bill scams caught 3%). Real scammers write differently from an LLM.

What it adds (sources in sms/real/SOURCES.md):
- real scam reports from Indian numbers/brands (IMC 2025 smishing dataset), labelled by RULES (below),
  only when the rules are confident; their accuracy is checked against the 298 hand labels first
- real genuine messages from the UCI collection that are in neither training nor test
Leakage guard: every candidate that is a near-copy of ANY test message (character 5-gram Jaccard >= 0.5)
is removed, so the test still measures messages and templates the model has not memorised.

Run from the project folder:  python sms/build_train_v2.py   -> sms/train_sms_v2.csv, sms/real/weak_label_check.json
"""
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REAL = HERE / "real"
IMC_URL = "https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/main/dataset/final_dataset_output.csv"
INDIAN_BRANDS = ["State Bank of India", "Paytm", "HDFC Bank", "Airtel", "ICICI Bank", "Axis Bank", "Kotak Mahindra Bank",
                 "Jio", "Reliance Jio", "PhonePe", "India Post", "Punjab National Bank", "Bank of Baroda", "Canara Bank",
                 "BSNL", "Vodafone Idea", "Flipkart", "IRCTC", "Income Tax Department", "UIDAI", "Google Pay"]
INDIAN_LANGS = ["Hindi", "Marathi", "Bengali", "Kannada", "Tamil", "Telugu", "Gujarati"]

# ---- weak labelling rules: (scam_type, pattern). First match wins. Only scams are labelled by rule.
TYPE_RULES = [
    ("bill", r"electric|bijli|power will be|disconnect"),
    ("kyc", r"k\.?\W?y\.?\W?c|pan\s?card|pan\s?(no|number)|aadha?a?r|document.{0,30}(pending|expire|verif)|e-?kyc"),
    ("prize", r"\bwon\b|\bwin(ner)?\b|lucky|prize|lottery|kbc|reward point|points worth|cashback reward|award"),
    ("job", r"\bjob\b|hiring|salary|part.?time|work from home|data entry|task"),
    ("loan", r"\bloan\b|emi\b"),
    ("delivery", r"deliver|parcel|courier|shipment|package"),
    ("investment", r"invest|trading|stock|crypto|profit"),
    ("account_block", r"block|suspend|clos(e|ed)|hold|deactivat|locked"),
]
# a real report is only used as a training scam if it shows a scam ACTION: pressure + a way to act
PRESSURE = re.compile(r"block|suspend|expir|disconnect|clos(e|ed)|won|winner|prize|lucky|urgent|immediately|today|within|last date|claim|kbc", re.I)
ACTION = re.compile(r"<URL>|<PHONE_NUMBER>|click|call|contact|link|send (your )?(name|details)|whats-?app|download|visit|redeem", re.I)
GENUINE = re.compile(r"\bOTP\b|is your (one time|verification)|debited|credited with|txn|transaction (id|of rs)|order (no|#|number)"
                     r"|dispatched|delivered by|recharge (of|is) successful|available (bal|credit)|service request", re.I)


def weak_label(text):
    t = str(text)
    if GENUINE.search(t) and not re.search(r"won|prize|block|suspend|kyc|electric", t, re.I):
        return None                        # looks like a genuine alert: not used (too risky to call it either way)
    if not (PRESSURE.search(t) and ACTION.search(t)):
        return None
    for st, pat in TYPE_RULES:
        if re.search(pat, t, re.I):
            return st
    return "other"


def shingles(t, k=5):
    t = re.sub(r"<[A-Z_]+>|\[NUMBER\]|\d+", " ", str(t).lower())
    t = re.sub(r"\s+", " ", t)
    return {t[i:i + k] for i in range(max(len(t) - k + 1, 1))}


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def main():
    import sys
    sys.path.insert(0, str(HERE))
    from make_real_test import detag

    # 1. how good are the rules? check on the hand-labelled messages
    hand = pd.read_csv(REAL / "real_sms_labels.csv")
    hand = hand[hand.my_label != "U"]
    wl = hand.text.map(weak_label)
    used = wl.notna()
    check = {"hand_labelled": int(len(hand)), "rules_fire_on": int(used.sum()),
             "of_those_truly_scam": round(float((hand.my_label[used] == "scam").mean()), 3),
             "scam_type_agrees": round(float((wl[used & (hand.my_label == "scam")] == hand.my_type[used & (hand.my_label == "scam")]).mean()), 3),
             "real_scams_covered": round(float(used[hand.my_label == "scam"].mean()), 3)}
    (REAL / "weak_label_check.json").write_text(json.dumps(check, indent=2))
    print("weak labels vs hand labels:", check)

    # 2. candidates: Indian reports, not in the hand-labelled sample
    imc_file = REAL / "imc2025_final_dataset_output.csv"
    if not imc_file.exists():
        import urllib.request
        print("downloading the IMC 2025 dataset (9 MB) ...")
        urllib.request.urlretrieve(IMC_URL, imc_file)
    d = pd.read_csv(imc_file, low_memory=False)
    ind = d[((d.original_network_country == "IND") | d.language.isin(INDIAN_LANGS) | d.named_entity.isin(INDIAN_BRANDS))
            & d.language.isin(["English"] + INDIAN_LANGS) & d.text.notna() & (d.text.str.len() >= 20)].copy()
    ind = ind[~ind.text.isin(set(hand.text))]

    # 3. leakage guard against the WHOLE real test set (hand-labelled incl. 'U', plus the UCI ham)
    test = pd.read_csv(HERE / "test_sms_real.csv", encoding="utf-8-sig")
    test_sh = [shingles(t) for t in list(test.text) + list(pd.read_csv(REAL / "real_sms_labels.csv").text)]
    ind["weak_type"] = ind.text.map(weak_label)
    ind = ind[ind.weak_type.notna()]
    ind["sh"] = ind.text.map(shingles)
    near = ind.sh.map(lambda s: max(jaccard(s, t) for t in test_sh) >= 0.5)
    print(f"candidates {len(ind)}, near-copies of test messages removed: {int(near.sum())}")
    ind = ind[~near]
    # de-duplicate among themselves, cap each type so KYC/bill templates don't swamp training
    ind["key"] = ind.text.map(lambda t: re.sub(r"\W+|\d+", "", str(t).lower())[:80])
    ind = ind.drop_duplicates("key")
    ind = pd.concat([g.sample(min(len(g), 150), random_state=7) for _, g in ind.groupby("weak_type")])
    real_scams = pd.DataFrame({"text": [detag(t, s) for t, s in zip(ind.text, ind.url_shortener)], "label": "scam",
                               "scam_type": ind.weak_type.values, "language": ind.language.str.lower().values,
                               "source": "imc2025_weak_label"})

    # 4. real genuine messages not used anywhere else
    import urllib.request
    uci_file = REAL / "uci_sms.tsv"
    if not uci_file.exists():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv", uci_file)
    uci = pd.read_csv(uci_file, sep="\t", header=None, names=["label", "text"])
    train = pd.read_csv(HERE / "train_sms.csv", encoding="utf-8-sig")
    norm = lambda x: re.sub(r"\W+", " ", str(x).lower()).strip()  # noqa: E731
    seen = set(train.text.map(norm)) | set(test.text.map(norm))
    ham = uci[(uci.label == "ham") & (uci.text.str.len() >= 25) & ~uci.text.map(norm).isin(seen)].drop_duplicates("text")
    ham = ham.sample(min(len(ham), 400), random_state=11)
    real_ham = pd.DataFrame({"text": ham.text, "label": "normal", "scam_type": "", "language": "english",
                             "source": "uci_ham_extra"})

    v2 = pd.concat([train, real_scams, real_ham], ignore_index=True).sample(frac=1, random_state=7)
    v2.to_csv(HERE / "train_sms_v2.csv", index=False, encoding="utf-8-sig")
    print(f"train_sms_v2.csv: {len(v2)} messages (v1 {len(train)} + {len(real_scams)} real scams + {len(real_ham)} real genuine)")
    print("real scams by type:", real_scams.scam_type.value_counts().to_dict())
    print("labels:", v2.label.value_counts().to_dict())


if __name__ == "__main__":
    main()
