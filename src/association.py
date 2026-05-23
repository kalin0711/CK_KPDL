"""
Luật kết hợp (Apriori): cặp thể loại thường được người dùng cài cùng nhau.
Giả định: mỗi game có tập genres/tags → transaction = tập thể loại của game đó.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"


def parse_genre_list(raw: str) -> list[str]:
    if not isinstance(raw, str):
        return []
    parts = re.split(r"[,;|]", raw)
    return [p.strip().title() for p in parts if p.strip()]


def run_apriori(min_support: float = 0.05, min_confidence: float = 0.4) -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / "games_clean.csv")
    transactions = df["genres"].apply(parse_genre_list).tolist()
    transactions = [t for t in transactions if t]

    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    ohe = pd.DataFrame(te_ary, columns=te.columns_)

    freq = apriori(ohe, min_support=min_support, use_colnames=True)
    if freq.empty:
        return pd.DataFrame()

    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    rules.to_csv(PROC_DIR / "association_rules.csv", index=False)
    return rules


if __name__ == "__main__":
    rules = run_apriori()
    if rules.empty:
        print("Không có luật — hạ min_support hoặc thêm dữ liệu.")
    else:
        print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(10))
