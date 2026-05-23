# Hướng dẫn code ĐỀ 14 (chi tiết)

## Luồng tổng thể

```mermaid
flowchart LR
    A[Dataset Steam/IGDB] --> B[Tiền xử lý]
    B --> C1[Vector ảnh]
    B --> C2[Vector mô tả TF-IDF]
    C1 --> D[K-Means phong cách]
    C2 --> D
    C1 --> E[KNN thể loại]
    C2 --> E
    F[Tags/Genres] --> G[Apriori cặp thể loại]
    C1 --> H[Gợi ý cosine]
    C2 --> H
```

## Bạn vừa tải bộ Steam (6 file CSV)?

Các file trong thư mục `CK_KPDL`:
- `steam.csv` — tên, genres, tags, giá...
- `steam_description_data.csv` — mô tả
- `steam_media_data.csv` — URL ảnh header
- `steamspy_tag_data.csv` — tags chi tiết (tùy chọn)

**Làm lần lượt:**

```powershell
cd c:\Users\admin\Desktop\CK_KPDL
.\.venv\Scripts\activate

# 1) Gộp CSV -> data/raw/games.csv (800 game, đổi --limit nếu cần)
python scripts\prepare_steam_dataset.py --limit 800

# 2) Tải ảnh header (bắt đầu 200-300, sau tăng dần)
python scripts\download_steam_images.py --limit 300

# 3) Chạy K-Means, KNN, Apriori, gợi ý
python main.py --recommend 730 --top 5
```

Muốn dùng **toàn bộ ~27.000 game**: `python scripts\prepare_steam_dataset.py --no-limit` (chạy lâu, cần nhiều RAM).

## Giao diện sản phẩm (Streamlit)

**Input:** upload ảnh màn hình chơi + nhập mô tả → **Output:** danh sách game gợi ý.

```powershell
streamlit run app.py
```

Hoặc double-click `run_app.bat` → http://localhost:8501

Cần có `data/processed/tfidf_vectorizer.joblib` (tạo khi chạy `python -m src.preprocess`).

---

## Bước 1 — Thu thập dữ liệu

### Cách A: Kaggle (nhanh nhất)
1. Tải dataset có cột: tên, mô tả, genres/tags, `appid`.
2. Lưu thành `data/raw/games.csv`.
3. Tải ảnh header Steam (tùy chọn):
   - URL: `https://cdn.cloudflare.steamstatic.com/steam/apps/{appid}/header.jpg`
   - Lưu: `data/screenshots/{appid}.jpg`

### Cách B: IGDB API
- Đăng ký Twitch Developer → lấy Client ID + Secret.
- Gọi API lấy `summary`, `genres`, `screenshots`.

**Lưu ý báo cáo:** Ghi rõ nguồn, số game, số có ảnh, thời gian thu thập.

## Bước 2 — Tiền xử lý (`src/preprocess.py`)

| Yêu cầu đề | Cách làm trong code |
|------------|---------------------|
| Làm sạch mô tả | `clean_description()`: bỏ HTML, lowercase, bỏ ký tự đặc biệt |
| Trích đặc trưng ảnh | Histogram RGB + Sobel (64 chiều). Nâng cấp: ResNet50 qua `torchvision` |
| Vector mô tả | TF-IDF, `max_features=500` |

**Nâng cao (điểm cộng):** Dùng `sentence-transformers` (`all-MiniLM-L6-v2`) thay TF-IDF.

## Bước 3 — K-Means (`src/clustering.py`)

- Ghép vector ảnh + text (chuẩn hóa `StandardScaler`, trọng số 0.5/0.5).
- Chọn `k`: thử 5–15, vẽ **elbow** + **silhouette**.
- Giải thích cụm: lấy 3 game/cụm, xem genres chung → “cụm FPS”, “cụm RPG”...

## Bước 4 — KNN (`src/classification.py`)

- Nhãn: thể loại chính từ `genres` (map từ khóa → Action/RPG/Strategy...).
- Chia train/test 80/20, `stratify=y`.
- Metric: `cosine` (phù hợp TF-IDF + histogram).
- Báo cáo: `accuracy`, `classification_report`, **confusion matrix** (vẽ bằng seaborn).

## Bước 5 — Luật kết hợp (`src/association.py`)

- Mỗi game = một **transaction** = tập thể loại/tags.
- Apriori: `min_support=0.05`, `min_confidence=0.4`.
- Đọc kết quả: `{Action} → {Free to Play}` nghĩa là game Action thường kèm tag Free to Play.
- **Lift > 1**: hai thể loại có liên kết mạnh hơn ngẫu nhiên.

## Bước 6 — Gợi ý đa phương tiện (`src/recommend.py`)

1. **Content-based:** cosine similarity trên vector ghép (ảnh + mô tả).
2. **Theo cụm:** game tương tự trong cùng nhãn K-Means.
3. **Kết hợp luật:** sau khi gợi ý game A, gợi ý thêm game có thể loại `consequent` từ Apriori.

Demo CLI:
```bash
python main.py --recommend 570 --top 5
```

## Chạy thử nhanh (sample)

```powershell
cd c:\Users\admin\Desktop\CK_KPDL
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python scripts\create_dummy_screenshots.py
copy data\raw\sample_games.csv data\raw\games.csv
python main.py
```

## Cấu trúc slide/báo cáo gợi ý

1. Giới thiệu & dataset  
2. Tiền xử lý (ảnh + text)  
3. K-Means + minh họa cụm  
4. KNN + ma trận nhầm lẫn  
5. Apriori + bảng top rules  
6. Demo gợi ý + hạn chế / hướng phát triển  

## Hạn chế thường gặp

- Ít ảnh → vector ảnh toàn 0 → chỉ dựa text.
- Genres không chuẩn → chỉnh `GENRE_KEYWORDS` trong `classification.py`.
- Apriori cần ≥ vài trăm game và tags đa dạng.
