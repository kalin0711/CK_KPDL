"""
Phân lớp KNN: thể loại game (Action, RPG, Strategy, ...).
Nhãn lấy từ cột genres (thể loại đầu tiên nếu có nhiều).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"

# Map tag Steam / từ khóa → nhóm thể loại chính (mở rộng tùy dataset)
GENRE_KEYWORDS = {
    "Action": ["action", "fps", "shooter", "fighting", "beat"],
    "RPG": ["rpg", "role", "jrpg", "roguelike", "dungeon"],
    "Strategy": ["strategy", "tactical", "rts", "turn-based", "4x", "moba"],
    "Adventure": ["adventure", "puzzle", "platform", "exploration"],
    "Simulation": ["simulation", "sim", "management", "farming"],
    "Sports": ["sports", "racing", "football"],
}


def normalize_genre(raw: str) -> str:
    if not isinstance(raw, str):
        return "Other"
    raw_l = raw.lower()
    for label, keys in GENRE_KEYWORDS.items():
        if any(k in raw_l for k in keys):
            return label
    # Lấy token đầu nếu dạng "Action, Indie"
    first = re.split(r"[,;|]", raw_l)[0].strip()
    return first.title() if first else "Other"


def build_feature_matrix() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    df = pd.read_csv(PROC_DIR / "games_clean.csv")
    img = np.load(PROC_DIR / "image_features.npy")
    txt = np.load(PROC_DIR / "text_features.npy")
    X = np.hstack([StandardScaler().fit_transform(img), StandardScaler().fit_transform(txt)])
    y = df["genres"].apply(normalize_genre).values
    return X, y, df


def run_knn(n_neighbors: int = 5, test_size: float = 0.2, random_state: int = 42) -> dict:
    X, y_raw, df = build_feature_matrix()
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # Bỏ lớp quá ít mẫu (< 2)
    counts = pd.Series(y).value_counts()
    valid_mask = pd.Series(y).map(counts) >= 2
    X, y = X[valid_mask.values], y[valid_mask.values]
    df = df.loc[valid_mask.values].reset_index(drop=True)

    counts_f = pd.Series(y).value_counts()
    stratify = y if len(counts_f) >= 2 and counts_f.min() >= 2 and len(y) >= 10 else None
    split_kw = dict(test_size=test_size, random_state=random_state)
    if stratify is not None:
        split_kw["stratify"] = stratify
    X_train, X_test, y_train, y_test = train_test_split(X, y, **split_kw)

    k = min(n_neighbors, len(X_train))
    clf = KNeighborsClassifier(n_neighbors=max(1, k), metric="cosine")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    labels = np.unique(np.concatenate([y_train, y_test, y_pred]))
    target_names = [le.classes_[i] for i in labels]
    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_test, y_pred)

    import joblib

    joblib.dump({"model": clf, "label_encoder": le}, PROC_DIR / "knn_model.joblib")

    return {
        "accuracy": report["accuracy"],
        "report": report,
        "confusion_matrix": cm.tolist(),
        "classes": list(le.classes_),
        "model": clf,
        "label_encoder": le,
    }


if __name__ == "__main__":
    r = run_knn()
    print(f"KNN accuracy: {r['accuracy']:.3f}")
