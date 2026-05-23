# ĐỀ 14: Gợi ý trò chơi điện tử (ảnh màn hình + mô tả)

## Cấu trúc dự án

```
CK_KPDL/
├── data/
│   ├── raw/              # CSV tải về (Steam/IGDB)
│   ├── screenshots/      # Ảnh theo appid hoặc game_id
│   └── processed/        # features.npy, games_clean.csv
├── src/
│   ├── preprocess.py     # Làm sạch mô tả + trích đặc trưng ảnh
│   ├── clustering.py     # K-Means
│   ├── classification.py # KNN thể loại
│   ├── association.py    # Luật kết hợp (Apriori)
│   └── recommend.py      # Gợi ý đa phương tiện
├── notebooks/            # (tùy chọn) EDA, báo cáo
├── main.py               # Chạy pipeline đầy đủ
└── requirements.txt
```

## Bộ dữ liệu gợi ý

| Nguồn | Link | Ghi chú |
|-------|------|---------|
| Steam Games | [Kaggle: steam-games-dataset](https://www.kaggle.com/datasets) | Có tên, mô tả, tags, genres |
| Steam + ảnh | Tự crawl header/screenshot qua Steam Store API | Cần `appid` |
| IGDB | [api.igdb.com](https://api.igdb.com/) | Cần Twitch Client ID |

**Cột tối thiểu cần có:** `game_id`, `name`, `description`, `genres` (hoặc tags), đường dẫn ảnh hoặc URL screenshot.

Đặt file CSV vào `data/raw/games.csv` với cột ví dụ:
`appid,name,description,genres,screenshot_path`

## Cài đặt

```bash
cd CK_KPDL
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Chạy pipeline

```bash
# 1) Tiền xử lý (ảnh + text)
python -m src.preprocess --csv data/raw/games.csv

# 2) K-Means, KNN, Apriori, gợi ý
python main.py

# Gợi ý 1 game theo id
python main.py --recommend 570 --top 5
```

## Báo cáo đề nên có

1. Mô tả dataset và tiền xử lý  
2. K-Means: số cụm, silhouette, ví dụ cụm  
3. KNN: accuracy/F1 trên tập test, confusion matrix  
4. Apriori: top rules (support, confidence, lift)  
5. Demo gợi ý: input ảnh/mô tả → top-N game  
