"""
Tai anh tu cot image_url trong games.csv (gameplay screenshot, fallback header).

Chay:
  python scripts/download_steam_images.py --limit 200
  python scripts/download_steam_images.py --limit 2000 --force
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
GAMES_CSV = ROOT / "data" / "raw" / "games.csv"
OUT_DIR = ROOT / "data" / "screenshots"


def download_one(url: str, dest: Path, session: requests.Session, force: bool = False) -> bool:
    if not force and dest.exists() and dest.stat().st_size > 1000:
        return True
    if not url or not isinstance(url, str) or not url.startswith("http"):
        return False
    try:
        r = session.get(url, timeout=15)
        if r.status_code == 200 and len(r.content) > 500:
            dest.write_bytes(r.content)
            return True
    except requests.RequestException:
        pass
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=GAMES_CSV)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--delay", type=float, default=0.15, help="Giay giua moi request")
    parser.add_argument("--force", action="store_true", help="Tai lai ca khi da co file")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    if "image_url" not in df.columns:
        print("CSV khong co image_url. Chay prepare_steam_dataset.py truoc.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subset = df.head(args.limit)
    session = requests.Session()
    session.headers["User-Agent"] = "CK_KPDL-student-project/1.0"

    ok = 0
    for _, row in tqdm(subset.iterrows(), total=len(subset), desc="download"):
        gid = row["game_id"]
        dest = OUT_DIR / f"{gid}.jpg"
        if download_one(str(row.get("image_url", "")), dest, session, force=args.force):
            ok += 1
        time.sleep(args.delay)

    print(f"Done: {ok}/{len(subset)} images in {OUT_DIR}")


if __name__ == "__main__":
    main()
