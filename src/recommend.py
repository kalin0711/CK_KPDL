"""
He thong goi y da phuong tien: anh man hinh choi + mo ta -> danh sach game.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from src.preprocess import clean_description, extract_image_features_from_array

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"


class MultimodalRecommender:
    def __init__(self, image_weight: float = 0.45):
        self.df = pd.read_csv(PROC_DIR / "games_clean.csv")
        img = np.load(PROC_DIR / "image_features.npy")
        txt = np.load(PROC_DIR / "text_features.npy")
        self.image_weight = image_weight
        self._img_scaler = StandardScaler().fit(img)
        self._txt_scaler = StandardScaler().fit(txt)
        self._img = self._img_scaler.transform(img)
        self._txt = self._txt_scaler.transform(txt)
        self._combined = np.hstack(
            [self._img * image_weight, self._txt * (1 - image_weight)]
        )
        vec_path = PROC_DIR / "tfidf_vectorizer.joblib"
        if not vec_path.exists():
            raise FileNotFoundError(
                "Thieu tfidf_vectorizer.joblib — chay: python -m src.preprocess --csv data/raw/games.csv"
            )
        self._vectorizer = joblib.load(vec_path)

    def vectorize_text(self, description: str) -> np.ndarray:
        clean = clean_description(description)
        return self._vectorizer.transform([clean]).toarray().astype(np.float32)[0]

    def recommend_from_inputs(
        self,
        image_rgb: np.ndarray | None,
        description: str,
        top_n: int = 5,
    ) -> pd.DataFrame:
        """
        Input: anh (RGB numpy) + mo ta.
        Output: top_n game goi y.
        """
        if image_rgb is None:
            raise ValueError("Can upload anh man hinh choi.")
        if not description or not str(description).strip():
            raise ValueError("Can nhap mo ta tro choi.")

        img_vec = extract_image_features_from_array(image_rgb)
        txt_vec = self.vectorize_text(description)

        q_img = self._img_scaler.transform(img_vec.reshape(1, -1)) * self.image_weight
        q_txt = self._txt_scaler.transform(txt_vec.reshape(1, -1)) * (1 - self.image_weight)
        q = np.hstack([q_img, q_txt])

        sims = cosine_similarity(q, self._combined)[0]
        order = np.argsort(-sims)[:top_n]
        rows = []
        for i in order:
            rows.append(
                {
                    "game_id": int(self.df.iloc[i]["game_id"]),
                    "name": self.df.iloc[i]["name"],
                    "genres": self.df.iloc[i]["genres"],
                    "score": float(sims[i]),
                }
            )
        return pd.DataFrame(rows)
