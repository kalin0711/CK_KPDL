"""Tạo ảnh giả cho sample (chạy 1 lần khi demo không có ảnh thật)."""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)

ids = [570, 730, 1091500, 271590, 578080, 1245620, 105600, 400, 8930, 1172470, 440, 252490, 346110, 294100, 236390]
for i, gid in enumerate(ids):
    rng = np.random.default_rng(gid)
    arr = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
    arr[:, :, i % 3] = np.clip(arr[:, :, i % 3] + 80, 0, 255)
    Image.fromarray(arr).save(OUT / f"{gid}.jpg")
print(f"Created {len(ids)} images in {OUT}")
