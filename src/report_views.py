"""Bang so lieu va bieu do cho giao dien / bao cao."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "games.csv"


def format_rule_cell(val) -> str:
    s = str(val)
    return s.replace("frozenset", "").replace("{", "").replace("}", "").replace("'", "")


def dataset_stats_table() -> pd.DataFrame:
    rows = []
    clean = PROC / "games_clean.csv"
    if clean.exists():
        df = pd.read_csv(clean)
        rows.append({"Chi so": "So game (da xu ly)", "Gia tri": len(df)})
        if "image_kind" in df.columns:
            n_gp = (df["image_kind"] == "gameplay").sum()
            rows.append({"Chi so": "Anh gameplay", "Gia tri": int(n_gp)})
    if RAW.exists():
        raw = pd.read_csv(RAW)
        rows.append({"Chi so": "So game (raw CSV)", "Gia tri": len(raw)})
    shots = list((ROOT / "data" / "screenshots").glob("*.jpg"))
    rows.append({"Chi so": "So file anh screenshots/", "Gia tri": len(shots)})
    feat_img = PROC / "image_features.npy"
    if feat_img.exists():
        arr = np.load(feat_img)
        rows.append({"Chi so": "Chieu vector anh", "Gia tri": arr.shape[1]})
        rows.append({"Chi so": "Chieu vector mo ta (TF-IDF)", "Gia tri": np.load(PROC / "text_features.npy").shape[1]})
    return pd.DataFrame(rows)


def preprocess_summary_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Buoc": "Lam sach mo ta", "Mo ta": "Bo HTML, lowercase, bo ky tu dac biet"},
            {"Buoc": "Vector mo ta", "Mo ta": "TF-IDF, max_features=500, stop_words=english"},
            {"Buoc": "Vector anh", "Mo ta": "Histogram RGB 48D + Sobel edge 16D = 64 chieu"},
            {"Buoc": "Goi y", "Mo ta": "Chuan hoa StandardScaler, cosine similarity, trong so anh ~0.45"},
        ]
    )


def cluster_distribution_chart() -> plt.Figure:
    df = pd.read_csv(PROC / "games_with_clusters.csv")
    counts = df["cluster"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 4))
    counts.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
    ax.set_xlabel("Cum K-Means")
    ax.set_ylabel("So game")
    ax.set_title("Phan bo game theo cum K-Means (k=8)")
    plt.tight_layout()
    return fig


def cluster_samples_table(cluster_id: int, n: int = 8) -> pd.DataFrame:
    df = pd.read_csv(PROC / "games_with_clusters.csv")
    sub = df[df["cluster"] == cluster_id][["game_id", "name", "genres"]].head(n)
    return sub.rename(columns={"game_id": "ID", "name": "Ten", "genres": "The loai"})


def kmeans_metrics_table(km: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Chi so": "So cum (k)", "Gia tri": km["n_clusters"]},
            {"Chi so": "Silhouette", "Gia tri": f"{km['silhouette']:.4f}"},
            {"Chi so": "Inertia", "Gia tri": f"{km['inertia']:.2f}"},
        ]
    )


def knn_summary_table(knn: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Chi so": "Accuracy (test 20%)", "Gia tri": f"{knn['accuracy']:.4f}"}])


def knn_per_class_table(knn: dict) -> pd.DataFrame:
    rows = []
    for label, stats in knn["report"].items():
        if label in ("accuracy", "macro avg", "weighted avg") or not isinstance(stats, dict):
            continue
        rows.append(
            {
                "The loai": label,
                "Precision": round(stats.get("precision", 0), 3),
                "Recall": round(stats.get("recall", 0), 3),
                "F1": round(stats.get("f1-score", 0), 3),
                "Support": int(stats.get("support", 0)),
            }
        )
    return pd.DataFrame(rows)


def _knn_class_labels_by_support(knn: dict) -> list[str]:
    rows = []
    for label, stats in knn["report"].items():
        if isinstance(stats, dict) and "support" in stats:
            rows.append((label, stats["support"]))
    rows.sort(key=lambda x: -x[1])
    return [r[0] for r in rows]


def confusion_matrix_figure(knn: dict, max_classes: int = 12) -> plt.Figure:
    cm = np.array(knn["confusion_matrix"])
    n = cm.shape[0]
    ordered = _knn_class_labels_by_support(knn)
    ticks = ordered[:n] if len(ordered) >= n else ordered + [str(i) for i in range(len(ordered), n)]
    if len(ticks) > max_classes:
        ticks = ticks[:max_classes]
        cm = cm[:max_classes, :max_classes]
    fig, ax = plt.subplots(figsize=(10, max(6, len(ticks) * 0.45)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=ticks, yticklabels=ticks, ax=ax)
    ax.set_xlabel("Du doan")
    ax.set_ylabel("Thuc te")
    ax.set_title("Confusion matrix — KNN phan loai the loai")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    return fig


def apriori_rules_table(top: int = 15) -> pd.DataFrame:
    path = PROC / "association_rules.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path).head(top).copy()
    df["antecedents"] = df["antecedents"].map(format_rule_cell)
    df["consequents"] = df["consequents"].map(format_rule_cell)
    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    return df[[c for c in cols if c in df.columns]].rename(
        columns={
            "antecedents": "Neu (A)",
            "consequents": "Thi (B)",
            "support": "Support",
            "confidence": "Confidence",
            "lift": "Lift",
        }
    )


def apriori_lift_chart(top: int = 10) -> plt.Figure:
    df = apriori_rules_table(top)
    if df.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Chua co luat", ha="center")
        return fig
    labels = df["Neu (A)"] + " → " + df["Thi (B)"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(labels[::-1], df["Lift"][::-1], color="coral")
    ax.set_xlabel("Lift")
    ax.set_title("Top luat ket hop (Apriori) — Lift cao")
    plt.tight_layout()
    return fig
