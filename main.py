"""
Pipeline đầy đủ ĐỀ 14.
Chạy: python main.py
Gợi ý: python main.py --recommend 570 --top 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.association import run_apriori
from src.classification import run_knn
from src.clustering import run_kmeans
from src.preprocess import run_preprocess
from src.recommend import MultimodalRecommender

ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "raw" / "games.csv"


def main():
    parser = argparse.ArgumentParser(description="ĐỀ 14 - Game recommendation pipeline")
    parser.add_argument("--csv", default=str(RAW_CSV), help="Đường dẫn CSV game")
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--recommend", type=int, default=None, help="game_id để gợi ý")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    if not args.skip_preprocess:
        if not Path(args.csv).exists():
            print(f"Missing CSV: {args.csv}. See data/raw/sample_games.csv and README.")
            return
        print("=== 1. Preprocess ===")
        run_preprocess(Path(args.csv))

    print("\n=== 2. K-Means ===")
    km = run_kmeans(n_clusters=args.clusters)
    print(f"Silhouette: {km['silhouette']:.4f}")

    print("\n=== 3. KNN ===")
    knn = run_knn()
    print(f"Accuracy: {knn['accuracy']:.4f}")
    print(f"Classes: {knn['classes']}")

    print("\n=== 4. Association rules (Apriori) ===")
    rules = run_apriori()
    if rules is not None and not rules.empty:
        print(rules[["antecedents", "consequents", "confidence", "lift"]].head(5).to_string())
    else:
        print("No rules found - need more games/tags.")

    if args.recommend is not None:
        import numpy as np
        import pandas as pd
        from PIL import Image

        from src.preprocess import SCREEN_DIR

        proc = Path(__file__).resolve().parent / "data" / "processed" / "games_clean.csv"
        print(f"\n=== 5. Recommend (anh + mo ta) query game_id={args.recommend} ===")
        df = pd.read_csv(proc)
        row = df[df["game_id"] == args.recommend]
        if row.empty:
            print(f"Khong tim thay game_id={args.recommend}")
        else:
            img_path = SCREEN_DIR / f"{args.recommend}.jpg"
            img_rgb = np.array(Image.open(img_path).convert("RGB"))
            desc = str(row.iloc[0].get("description", row.iloc[0].get("description_clean", "")))
            rec = MultimodalRecommender()
            print(rec.recommend_from_inputs(img_rgb, desc, top_n=args.top).to_string(index=False))


if __name__ == "__main__":
    main()
