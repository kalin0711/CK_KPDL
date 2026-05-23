"""
Tiền xử lý: làm sạch mô tả + trích đặc trưng ảnh màn hình.
Chạy: python -m src.preprocess --csv data/raw/games.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
SCREEN_DIR = ROOT / "data" / "screenshots"


def clean_description(text: str) -> str:
    """Làm sạch mô tả: HTML, ký tự đặc biệt, chuẩn hóa khoảng trắng."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_image_features_from_array(img_rgb: np.ndarray, size: tuple[int, int] = (64, 64)) -> np.ndarray:
    """Trich dac trung tu mang RGB (upload Streamlit)."""
    if img_rgb is None or img_rgb.size == 0:
        return np.zeros(64, dtype=np.float32)
    img = cv2.resize(img_rgb, size)
    hist_features = []
    for ch in range(3):
        hist = cv2.calcHist([img], [ch], None, [16], [0, 256])
        hist = hist.flatten() / (hist.sum() + 1e-8)
        hist_features.append(hist)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    edge_hist, _ = np.histogram(mag, bins=16, range=(0, float(mag.max()) + 1e-8))
    edge_hist = edge_hist.astype(np.float32)
    edge_hist /= edge_hist.sum() + 1e-8
    return np.concatenate([np.concatenate(hist_features), edge_hist]).astype(np.float32)


def extract_image_features(path: Path, size: tuple[int, int] = (64, 64)) -> np.ndarray:
    """
    Trích đặc trưng ảnh đơn giản (đủ cho bài tập):
    - Resize + histogram màu RGB (48 chiều)
    - Histogram gradient HOG-lite qua Sobel (16 chiều)
    Tổng ~64 chiều. Có thể thay bằng CNN pretrained (ResNet) nếu máy đủ mạnh.
    """
    if not path.exists():
        return np.zeros(64, dtype=np.float32)

    img = cv2.imread(str(path))
    if img is None:
        return np.zeros(64, dtype=np.float32)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, size)

    # Color histogram (16 bins / channel)
    hist_features = []
    for ch in range(3):
        hist = cv2.calcHist([img], [ch], None, [16], [0, 256])
        hist = hist.flatten() / (hist.sum() + 1e-8)
        hist_features.append(hist)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    edge_hist, _ = np.histogram(mag, bins=16, range=(0, float(mag.max()) + 1e-8))
    edge_hist = edge_hist.astype(np.float32)
    edge_hist /= edge_hist.sum() + 1e-8

    feat = np.concatenate([np.concatenate(hist_features), edge_hist]).astype(np.float32)
    return feat


def build_text_features(descriptions: list[str], max_features: int = 500) -> np.ndarray:
    """TF-IDF trên mô tả đã làm sạch."""
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
    return vectorizer.fit_transform(descriptions).toarray().astype(np.float32)


def load_games_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Chuẩn hóa tên cột
    col_map = {
        "appid": "game_id",
        "id": "game_id",
        "steam_appid": "game_id",
        "short_description": "description",
        "about_the_game": "description",
        "genre": "genres",
        "tags": "genres",
        "img_path": "screenshot_path",
        "image": "screenshot_path",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    required = {"game_id", "description"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV thiếu cột: {missing}. Cần ít nhất game_id, description.")
    if "genres" not in df.columns:
        df["genres"] = "Unknown"
    if "screenshot_path" not in df.columns:
        df["screenshot_path"] = ""
    if "name" not in df.columns:
        df["name"] = df["game_id"].astype(str)
    return df


def run_preprocess(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    df = load_games_csv(csv_path)

    df["description_clean"] = df["description"].apply(clean_description)

    image_feats = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="images"):
        rel = str(row.get("screenshot_path", "") or "").strip()
        if rel:
            img_path = Path(rel) if Path(rel).is_absolute() else SCREEN_DIR / rel
        else:
            img_path = SCREEN_DIR / f"{row['game_id']}.jpg"
        image_feats.append(extract_image_features(img_path))
    image_matrix = np.vstack(image_feats)

    vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
    text_matrix = vectorizer.fit_transform(df["description_clean"].tolist()).toarray().astype(np.float32)

    import joblib

    joblib.dump(vectorizer, PROC_DIR / "tfidf_vectorizer.joblib")

    # Lưu để các bước sau dùng lại
    np.save(PROC_DIR / "image_features.npy", image_matrix)
    np.save(PROC_DIR / "text_features.npy", text_matrix)
    df.to_csv(PROC_DIR / "games_clean.csv", index=False)

    print(f"Saved: {PROC_DIR}")
    print(f"  - games_clean.csv ({len(df)} games)")
    print(f"  - image_features.npy {image_matrix.shape}")
    print(f"  - text_features.npy {text_matrix.shape}")
    return df, image_matrix, text_matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=str(RAW_DIR / "games.csv"))
    args = parser.parse_args()
    run_preprocess(Path(args.csv))


if __name__ == "__main__":
    main()
