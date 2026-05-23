"""
Gop cac file Steam CSV -> data/raw/games.csv (dung cho pipeline).

Chay:
  python scripts/prepare_steam_dataset.py
  python scripts/prepare_steam_dataset.py --limit 800
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_OUT = ROOT / "data" / "raw" / "games.csv"


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Khong thay file: {path}")
    return pd.read_csv(path, **kwargs)


def first_gameplay_screenshot_url(screenshots_raw) -> str:
    """Lay URL anh gameplay dau tien tu cot screenshots (path_full 1920x1080)."""
    if pd.isna(screenshots_raw) or not str(screenshots_raw).strip():
        return ""
    try:
        items = ast.literal_eval(str(screenshots_raw))
        if items and isinstance(items[0], dict):
            return str(items[0].get("path_full", "") or "")
    except (ValueError, SyntaxError, TypeError):
        pass
    return ""


def build_games(
    steam_dir: Path,
    limit: int | None = None,
    min_desc_len: int = 30,
) -> pd.DataFrame:
    main = _read_csv(steam_dir / "steam.csv")
    desc = _read_csv(steam_dir / "steam_description_data.csv")
    media = _read_csv(
        steam_dir / "steam_media_data.csv",
        usecols=["steam_appid", "header_image", "screenshots"],
    )

    main = main.rename(columns={"appid": "game_id"})
    desc = desc.rename(columns={"steam_appid": "game_id"})
    media = media.rename(columns={"steam_appid": "game_id"})

    df = main.merge(desc, on="game_id", how="left").merge(media, on="game_id", how="left")

    # Uu tien anh gameplay (screenshot), fallback header neu khong co
    df["screenshot_url"] = df["screenshots"].apply(first_gameplay_screenshot_url)
    df["header_url"] = df["header_image"].fillna("").astype(str)
    df["image_kind"] = "gameplay"
    no_shot = df["screenshot_url"].str.len() == 0
    df.loc[no_shot, "image_kind"] = "header_fallback"
    df["image_url"] = df["screenshot_url"].where(~no_shot, df["header_url"])

    # Mo ta: uu tien short, neu ngan thi ghep about
    short = df["short_description"].fillna("").astype(str)
    about = df["about_the_game"].fillna("").astype(str)
    df["description"] = short.where(short.str.len() >= min_desc_len, about)
    df["description"] = df["description"].where(
        df["description"].str.len() >= min_desc_len,
        (short + " " + about).str.strip(),
    )

    # The loai + tags (cho KNN va Apriori)
    genres = df["genres"].fillna("").astype(str)
    tags = df["steamspy_tags"].fillna("").astype(str)
    df["genres"] = genres
    df["tags"] = tags.str.replace(";", ", ")
    df["genres_full"] = (genres + ", " + tags.str.replace(";", ", ")).str.strip(", ")

    df = df[df["description"].str.len() >= min_desc_len].copy()
    df = df.dropna(subset=["name"])
    df = df.drop_duplicates(subset=["game_id"])

    if limit:
        df = df.head(limit)

    out = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "name": df["name"],
            "description": df["description"],
            "genres": df["genres_full"],
            "screenshot_path": df["game_id"].astype(str) + ".jpg",
            "image_url": df["image_url"],
            "image_kind": df["image_kind"],
        }
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--steam-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Thu muc chua steam.csv, steam_description_data.csv, ...",
    )
    parser.add_argument("--limit", type=int, default=800, help="So game (None = tat ca)")
    parser.add_argument("--no-limit", action="store_true", help="Lay het ~27k game")
    args = parser.parse_args()

    limit = None if args.no_limit else args.limit
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)

    games = build_games(args.steam_dir, limit=limit)
    games.to_csv(RAW_OUT, index=False)
    n_gameplay = (games["image_kind"] == "gameplay").sum()
    n_header = len(games) - n_gameplay
    print(f"Saved {len(games)} games -> {RAW_OUT}")
    print(f"  gameplay screenshots: {n_gameplay}, header fallback: {n_header}")
    print("Next:")
    print(f"  python scripts/download_steam_images.py --limit {len(games)}")
    print("  python main.py")


if __name__ == "__main__":
    main()
