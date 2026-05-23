"""
Phân cụm K-Means: nhóm game theo phong cách đồ họa (ảnh) + lối chơi (mô tả).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"


def load_multimodal_features(
    image_weight: float = 0.5,
) -> tuple[np.ndarray, pd.DataFrame]:
    df = pd.read_csv(PROC_DIR / "games_clean.csv")
    img = np.load(PROC_DIR / "image_features.npy")
    txt = np.load(PROC_DIR / "text_features.npy")
    # Ghép đa phương tiện (cân bằng scale trước)
    scaler_img = StandardScaler()
    scaler_txt = StandardScaler()
    img_s = scaler_img.fit_transform(img)
    txt_s = scaler_txt.fit_transform(txt)
    combined = np.hstack([img_s * image_weight, txt_s * (1 - image_weight)])
    return combined, df


def run_kmeans(n_clusters: int = 8, random_state: int = 42) -> dict:
    X, df = load_multimodal_features()
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    df["cluster"] = labels

    sil = silhouette_score(X, labels) if len(set(labels)) > 1 else 0.0
    df.to_csv(PROC_DIR / "games_with_clusters.csv", index=False)
    np.save(PROC_DIR / "kmeans_labels.npy", labels)

    # Ví dụ game mỗi cụm
    samples = {}
    for c in range(n_clusters):
        sub = df[df["cluster"] == c].head(3)
        samples[c] = sub[["game_id", "name", "genres"]].to_dict("records")

    return {
        "n_clusters": n_clusters,
        "silhouette": float(sil),
        "inertia": float(km.inertia_),
        "samples_per_cluster": samples,
        "model": km,
    }


if __name__ == "__main__":
    result = run_kmeans()
    print(f"K-Means: {result['n_clusters']} cụm, silhouette={result['silhouette']:.3f}")
