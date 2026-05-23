# TIỂU LUẬN

## GỢI Ý TRÒ CHƠI ĐIỆN TỬ DỰA TRÊN ẢNH MÀN HÌNH CHƠI VÀ MÔ TẢ

**Đề tài số:** 14  
**Lĩnh vực:** Giải trí — Nền tảng phân phối trò chơi  
**Bộ dữ liệu:** Steam Games Dataset  

---

**Nhóm thực hiện:** [Điền tên nhóm / MSSV]  
**Giảng viên hướng dẫn:** [Điền tên]  
**Học kỳ / Năm học:** [Điền]  
**Ngày nộp:** [Điền ngày]

---

\newpage

## MỤC LỤC

1. [Mở đầu](#1-mở-đầu)  
2. [Cơ sở lý thuyết](#2-cơ-sở-lý-thuyết)  
3. [Giới thiệu bộ dữ liệu](#3-giới-thiệu-bộ-dữ-liệu)  
4. [Tiền xử lý dữ liệu](#4-tiền-xử-lý-dữ-liệu)  
5. [Phân cụm K-Means](#5-phân-cụm-k-means)  
6. [Phân lớp KNN](#6-phân-lớp-knn)  
7. [Luật kết hợp Apriori](#7-luật-kết-hợp-apriori)  
8. [Hệ thống gợi ý đa phương tiện](#8-hệ-thống-gợi-ý-đa-phương-tiện)  
9. [Đánh giá thực nghiệm](#9-đánh-giá-thực-nghiệm)  
10. [Kết luận và hướng phát triển](#10-kết-luận-và-hướng-phát-triển)  
[Tài liệu tham khảo](#tài-liệu-tham-khảo)  
[Phụ lục](#phụ-lục)

---

## 1. MỞ ĐẦU

### 1.1. Bối cảnh

Ngành công nghiệp game trên nền tảng số (Steam, Epic Games Store, v.v.) cung cấp hàng chục nghìn tựa game với metadata phong phú: mô tả văn bản, thể loại, tag, ảnh chụp màn hình trong game (screenshot), video quảng bá. Người dùng gặp khó khăn khi tìm game phù hợp sở thích — đặc biệt khi họ có **ảnh gameplay** hoặc **mô tả ngắn** về trải nghiệm mong muốn (ví dụ: “game FPS chiến thuật đồng đội, đồ họa thực tế”).

Hệ thống **gợi ý đa phương tiện** (multimodal recommendation) kết hợp thông tin từ **ảnh** và **văn bản** để tìm các game tương tự trong kho dữ liệu, hỗ trợ mô hình phân phối nội dung giống các nền tảng thương mại điện tử.

### 1.2. Mục tiêu đề tài

Đề tài 14 yêu cầu xây dựng pipeline học máy gồm:

| STT | Yêu cầu | Mục tiêu cụ thể |
|-----|---------|------------------|
| 1 | Tiền xử lý | Trích đặc trưng ảnh màn hình chơi; làm sạch mô tả game |
| 2 | Phân cụm | K-Means — nhóm game theo phong cách đồ họa và lối chơi |
| 3 | Phân lớp | KNN — phân loại thể loại (Action, RPG, Strategy, …) |
| 4 | Luật kết hợp | Apriori — tìm cặp thể loại/tag thường đi cùng nhau |
| 5 | Gợi ý | Hệ thống gợi ý đa phương tiện từ **ảnh + mô tả** |

### 1.3. Phạm vi thực hiện

- **Dữ liệu:** Steam Games Dataset (các file `steam.csv`, `steam_description_data.csv`, `steam_media_data.csv`), **10.000** game đầu tiên sau khi lọc mô tả hợp lệ.
- **Ảnh:** Screenshot gameplay (`path_full` từ Steam), không dùng ảnh banner/header.
- **Công cụ:** Python 3, scikit-learn, OpenCV, mlxtend, Streamlit.
- **Sản phẩm:** Mã nguồn (`src/`, `main.py`, `app.py`) và giao diện demo `streamlit run app.py`.

### 1.4. Cấu trúc báo cáo

Báo cáo trình bày lý thuyết ngắn gọn, mô tả dataset, từng bước xử lý, kết quả số liệu (bảng/biểu đồ), thiết kế hệ thống gợi ý, đánh giá và hướng mở rộng.

---

## 2. CƠ SỞ LÝ THUYẾT

### 2.1. Học máy trong gợi ý game

- **Phân cụm (Clustering):** Nhóm các điểm dữ liệu gần nhau trong không gian đặc trưng mà không cần nhãn. **K-Means** tối thiểu hóa tổng khoảng cách trong cụm; phù hợp khi số cụm *k* được chọn trước hoặc qua elbow/silhouette.
- **Phân lớp (Classification):** Học ánh xạ từ đặc trưng sang nhãn thể loại. **K-Nearest Neighbors (KNN)** dựa trên *k* mẫu gần nhất trong tập huấn luyện; phù hợp không gian vector TF-IDF + histogram ảnh khi dùng metric cosine.
- **Luật kết hợp:** **Apriori** khai phá các tập phổ biến (frequent itemsets) trên “giỏ” tag/thể loại của mỗi game; sinh luật dạng *A → B* với **support**, **confidence**, **lift**.

### 2.2. Đa phương tiện (Multimodal)

Mỗi game được biểu diễn bởi:

- **Kênh ảnh:** vector đặc trưng màu và cạnh (histogram RGB + Sobel).
- **Kênh văn bản:** vector TF-IDF từ mô tả đã làm sạch.

Hai vector được chuẩn hóa, ghép có trọng số, so sánh với toàn bộ kho bằng **cosine similarity** — đây là mô hình **content-based filtering**, không cần lịch sử người dùng.

### 2.3. Các chỉ số đánh giá

| Chỉ số | Ý nghĩa |
|--------|---------|
| **Silhouette** (K-Means) | Độ tách cụm, ∈ [-1, 1], càng cao càng tốt |
| **Accuracy / F1** (KNN) | Độ đúng phân lớp trên tập test |
| **Support, Confidence, Lift** (Apriori) | Độ mạnh và ý nghĩa thống kê của luật |
| **Cosine score** (Gợi ý) | Độ tương tự truy vấn–game |

---

## 3. GIỚI THIỆU BỘ DỮ LIỆU

### 3.1. Nguồn dữ liệu

Nhóm sử dụng **Steam Games Dataset** công khai (tổng hợp từ Steam Store), gồm các file:

| File | Nội dung chính |
|------|----------------|
| `steam.csv` | `appid`, tên, `genres`, `steamspy_tags`, giá, đánh giá, … |
| `steam_description_data.csv` | `short_description`, `about_the_game` |
| `steam_media_data.csv` | `header_image`, **`screenshots`** (URL ảnh gameplay) |

### 3.2. Quy trình thu thập và chọn mẫu

1. Ghép các bảng theo `appid` / `steam_appid` → `game_id`.
2. Lọc game có mô tả đủ dài (≥ 30 ký tự).
3. Lấy **ảnh gameplay đầu tiên** trong danh sách `screenshots` (độ phân giải 1920×1080).
4. Giới hạn **10.000** game cho khả năng tính toán và tải ảnh.

Script: `scripts/prepare_steam_dataset.py`, `scripts/download_steam_images.py`.

### 3.3. Thống kê mô tả (số liệu thực nghiệm)

**Bảng 3.1 — Thống kê bộ dữ liệu sau xử lý**

| Chỉ số | Giá trị |
|--------|---------|
| Số game | 10.000 |
| Số ảnh gameplay đã tải | 10.000 (100%) |
| Loại ảnh (`image_kind`) | `gameplay` |
| Chiều vector ảnh | 64 |
| Chiều vector mô tả (TF-IDF) | 500 |

**Hình 3.1** — Ví dụ ảnh màn hình chơi trong dataset: Counter-Strike (`10.jpg`), Dota 2 (`570.jpg`), Counter-Strike 2 (`730.jpg`).  
*(Chèn ảnh từ thư mục `data/screenshots/` hoặc từ tab Hướng dẫn trong app.)*

### 3.4. Đặc điểm nhãn thể loại

Cột `genres` và `steamspy_tags` trên Steam không chuẩn hóa tuyệt đối (một game có nhiều tag). Nhóm dùng:

- **Genres** gốc cho Apriori (mỗi game = tập tag).
- **Ánh xạ từ khóa** (`GENRE_KEYWORDS` trong `src/classification.py`) để gom nhãn chính cho KNN: Action, RPG, Strategy, Adventure, Simulation, Sports, …

---

## 4. TIỀN XỬ LÝ DỮ LIỆU

### 4.1. Làm sạch mô tả

Hàm `clean_description()` (`src/preprocess.py`):

1. Loại thẻ HTML (`<...>`).
2. Chuyển chữ thường.
3. Loại ký tự không phải chữ/số (giữ khoảng trắng).
4. Chuẩn hóa khoảng trắng thừa.

**Ví dụ:**

| Trước | Sau (rút gọn) |
|-------|----------------|
| `<p>Play the world's #1...</p>` | `play the world s number 1 online action game...` |

### 4.2. Trích đặc trưng văn bản

- **TF-IDF** với `max_features=500`, `stop_words='english'`.
- Vectorizer được **lưu** (`data/processed/tfidf_vectorizer.joblib`) để vector hóa mô tả truy vấn mới trên giao diện.

### 4.3. Trích đặc trưng ảnh màn hình chơi

Ảnh resize **64×64**, sau đó:

| Thành phần | Chiều | Mô tả |
|------------|-------|--------|
| Histogram RGB | 48 | 16 bin / kênh màu |
| Histogram gradient (Sobel) | 16 | Phân bố cường độ cạnh |

**Tổng: 64 chiều** — lưu tại `data/processed/image_features.npy`.

### 4.4. Bảng tóm tắt tiền xử lý

**Bảng 4.1 — Các bước tiền xử lý**

| Bước | Kỹ thuật | Đầu ra |
|------|----------|--------|
| Làm sạch mô tả | Regex, chuẩn hóa chuỗi | `description_clean` |
| Vector mô tả | TF-IDF | `text_features.npy` |
| Vector ảnh | OpenCV histogram + Sobel | `image_features.npy` |
| Metadata | CSV | `games_clean.csv` |

**Lệnh chạy:**

```bash
python -m src.preprocess --csv data/raw/games.csv
```

**Hình 4.1** — Bảng thống kê dataset trên giao diện (tab *Kết quả thuật toán*, mục 1).  
*(Chụp màn hình Streamlit.)*

---

## 5. PHÂN CỤM K-MEANS

### 5.1. Mục đích

Nhóm game theo **phong cách đồ họa** (đặc trưng ảnh) và **chủ đề/lối chơi** (đặc trưng mô tả) trong không gian ghép 564 chiều (64 + 500), sau `StandardScaler` và trọng số 50%–50%.

### 5.2. Thiết lập tham số

| Tham số | Giá trị |
|---------|---------|
| Thuật toán | K-Means (`sklearn.cluster.KMeans`) |
| Số cụm *k* | 8 |
| `n_init` | 10 |
| `random_state` | 42 |

### 5.3. Kết quả định lượng

**Bảng 5.1 — Chỉ số K-Means (10.000 game)**

| Chỉ số | Giá trị |
|--------|---------|
| Silhouette | **0,0080** |
| Inertia | (theo lần chạy `main.py`) |

Silhouette thấp phản ánh dữ liệu game đa dạng, ranh giới cụm không tách bạch hoàn toàn — phổ biến với đặc trưng histogram đơn giản trên tập heterogenous.

**Bảng 5.2 — Phân bố số game theo cụm**

| Cụm | Số game | Nhận xét sơ bộ (ví dụ game) |
|-----|---------|------------------------------|
| 0 | 2.200 | FPS cổ điển (Counter-Strike, Half-Life) |
| 1 | 485 | FPS multiplayer (Team Fortress Classic) |
| 2 | 186 | FPS / classic |
| 3 | 2.117 | FPS, sci-fi (Half-Life series) |
| 4 | 2.603 | FPS, WWII (Day of Defeat) |
| 5 | 212 | **Racing** (FlatOut, Xpand Rally) |
| 6 | 828 | Strategy / Simulation / một số action |
| 7 | 1.369 | Indie, Strategy, COD WWII FPS |

**Hình 5.1** — Biểu đồ cột phân bố cụm (tab *Kết quả thuật toán*, mục 2).  
**Hình 5.2** — Bảng game mẫu trong một cụm (dropdown chọn cụm trên app).

### 5.4. Phân tích

- Cụm **5** tách rõ nhóm **đua xe** — chứng tỏ đặc trưng ảnh + mô tả có khả năng phân biệt thể loại hình ảnh khác biệt.
- Các cụm **0–4, 7** chủ yếu chứa FPS/action — có thể gộp *k* nhỏ hơn hoặc dùng đặc trưng ảnh sâu hơn (CNN) trong tương lai.
- Kết quả cụm hỗ trợ **giải thích gợi ý** (game cùng cụm có phong cách tương đồng).

File kết quả: `data/processed/games_with_clusters.csv`.

---

## 6. PHÂN LỚP KNN

### 6.1. Mục đích

Phân loại **thể loại chính** của game (Action, RPG, Strategy, …) từ vector ghép ảnh + mô tả.

### 6.2. Thiết lập

| Tham số | Giá trị |
|---------|---------|
| Mô hình | `KNeighborsClassifier` |
| *k* (neighbors) | 5 |
| Metric | **cosine** |
| Tách dữ liệu | 80% train / 20% test, stratify (khi đủ mẫu/lớp) |

### 6.3. Kết quả

**Bảng 6.1 — Tổng hợp KNN**

| Chỉ số | Giá trị |
|--------|---------|
| **Accuracy (test)** | **48,20%** |

Độ chính xác trung bình phản ánh:

- Số lớp lớn, mất cân bằng (nhiều game Action/Indie).
- Nhãn suy từ tag không hoàn hảo so với “thể loại vàng”.
- Đặc trưng 64D + TF-IDF chưa nắm bắt hết ngữ nghĩa sâu.

**Bảng 6.2** — Precision / Recall / F1 theo từng thể loại: xuất từ tab *Kết quả thuật toán* mục 3 hoặc file log `main.py`.

**Hình 6.1** — Confusion matrix (heatmap) trên giao diện.  
**Hình 6.2** — Bảng F1 từng lớp.

### 6.4. Nhận xét

- KNN vẫn **phân tách được** một số lớp rõ (ví dụ Strategy, Simulation) khi từ khóa tag khớp.
- Cải thiện: giảm số lớp, dùng embedding câu (Sentence-BERT), hoặc chỉ phân loại 5 nhóm lớn (Action / RPG / Strategy / Sports / Other).

Model lưu tại: `data/processed/knn_model.joblib`.

---

## 7. LUẬT KẾT HỢP APRIORI

### 7.1. Mô hình hóa

- Mỗi **game** = một **transaction**.
- Mỗi **item** = một tag/thể loại (tách từ `genres` + `steamspy_tags` bằng dấu `,` / `;`).

### 7.2. Tham số

| Tham số | Giá trị |
|---------|---------|
| `min_support` | 0,05 |
| `min_confidence` | 0,40 |
| Công cụ | `mlxtend.frequent_patterns` |

### 7.3. Kết quả — Top luật (số liệu thực nghiệm)

**Bảng 7.1 — Một số luật tiêu biểu**

| Nếu (antecedent) | Thì (consequent) | Confidence | Lift |
|------------------|------------------|------------|------|
| RPG, Indie | Adventure | 0,544 | 1,504 |
| Action, Casual | Indie | 0,877 | 1,358 |
| Early Access | Indie | 0,854 | 1,321 |
| RPG | Adventure | 0,474 | 1,311 |
| FPS (trong tập tag) | Action | 1,000 | 2,141 |

**Giải thích:**

- **Lift > 1:** Hai tag xuất hiện cùng nhau nhiều hơn ngẫu nhiên.
- Luật **Action → Indie** / **Indie → Action** phản ánh tỷ lệ lớn game indie có yếu tố action trên Steam.
- Ứng dụng: sau khi gợi ý game A, có thể gợi ý thêm game có tag `consequent` mạnh.

**Hình 7.1** — Bảng top 15 luật trên app.  
**Hình 7.2** — Biểu đồ Lift (bar chart ngang).

File: `data/processed/association_rules.csv` (19 luật thỏa ngưỡng trong lần chạy).

---

## 8. HỆ THỐNG GỢI Ý ĐA PHƯƠNG TIỆN

### 8.1. Kiến trúc

```
[Input]
  Ảnh screenshot (upload)  ──► extract_image_features (64D)
  Mô tả text             ──► clean + TF-IDF (500D)
           │
           ▼
  StandardScaler + ghép vector (trọng số w ảnh ≈ 0,45)
           │
           ▼
  Cosine similarity với 10.000 game trong kho
           │
           ▼
[Output] Top-N game (game_id, tên, genres, điểm)
```

### 8.2. Luồng người dùng (giao diện)

1. Upload **ảnh màn hình chơi** (file JPG/PNG).
2. Nhập **mô tả** trò chơi (tiếng Anh khuyến nghị vì TF-IDF `english`).
3. Bấm **Gợi ý game**.
4. Hệ thống hiển thị bảng + thẻ kết quả (ảnh game trong kho, điểm tương đồng).

Triển khai: `app.py` (Streamlit), lõi: `src/recommend.py` — `recommend_from_inputs()`.

### 8.3. Công thức tương đồng

Cho truy vấn \(q\) và game \(i\):

\[
\text{sim}(q, i) = \cos\left(w \cdot \hat{v}_{img}^q \oplus (1-w) \cdot \hat{v}_{txt}^q,\; w \cdot \hat{v}_{img}^i \oplus (1-w) \cdot \hat{v}_{txt}^i\right)
\]

với \(\hat{v}\) là vector đã chuẩn hóa, \(\oplus\) là nối vector, \(w \in [0,1]\) điều chỉnh trên sidebar.

### 8.4. Ví dụ minh họa

**Truy vấn mẫu:** ảnh Dota 2 (`570.jpg`) + mô tả *"moba strategy action multiplayer"*.

**Kết quả kỳ vọng:** các game MOBA, RTS, action strategy (Dota-like, RTS, …) đứng đầu danh sách với điểm cosine cao.

**Hình 8.1** — Toàn màn hình tab *Gợi ý sản phẩm*: vùng INPUT (ảnh + mô tả) và OUTPUT (bảng + thẻ).  
*(Đây là hình chính cho mục “ảnh chụp màn hình kết quả” trong đề bài.)*

### 8.5. So sánh với gợi ý chỉ một phương tiện

| Chế độ | Hành vi |
|--------|---------|
| Chỉ ảnh (*w* → 1) | Ưu tiên màu sắc/bố cục hình ảnh |
| Chỉ mô tả (*w* → 0) | Ưu tiên từ khóa thể loại trong text |
| Kết hợp (*w* ≈ 0,45) | Cân bằng — **mặc định đề tài** |

---

## 9. ĐÁNH GIÁ THỰC NGHIỆM

### 9.1. Môi trường thực nghiệm

- Hệ điều hành: Windows 10/11  
- Python 3.13, thư viện trong `requirements.txt`  
- Thời gian tiền xử lý 10.000 ảnh: ~4 phút; KNN + K-Means: ~20–30 giây  

### 9.2. Đánh giá định lượng (tóm tắt)

| Thành phần | Chỉ số | Đánh giá ngắn |
|------------|--------|----------------|
| K-Means | Silhouette 0,008 | Cụm mềm; vẫn tách được nhóm Racing |
| KNN | Accuracy 48,2% | Chấp nhận được với nhãn tự động; cần cải thiện |
| Apriori | 19 luật, Lift > 1 | Có ý nghĩa marketing tag |
| Gợi ý | Cosine top-5/8 | Hợp lý khi truy vấn gần game trong kho |

### 9.3. Đánh giá định tính

- Người dùng thử upload screenshot FPS → top gợi ý thiên về action/FPS — **đúng hướng**.
- Mô tả tiếng Việt kém hơn tiếng Anh do TF-IDF `english` stop words.
- Giao diện Streamlit đáp ứng yêu cầu **sản phẩm demo** và **chụp hình báo cáo**.

### 9.4. Hạn chế

1. Một screenshot đại diện / game.  
2. Đặc trưng ảnh thủ công, chưa dùng deep learning.  
3. Không có đánh giá A/B với người dùng thật (precision@k trên ground truth).  
4. Silhouette và accuracy chưa cao — cần nêu rõ trong báo cáo và đề xuất hướng cải thiện.

---

## 10. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 10.1. Kết luận

Nhóm đã hoàn thành pipeline **Đề tài 14** trên **10.000 game Steam** với ảnh **gameplay** và mô tả văn bản:

1. Tiền xử lý ảnh (64D) và mô tả (TF-IDF 500D).  
2. Phân cụm K-Means (*k* = 8), phân tích phân bố cụm.  
3. Phân lớp KNN đạt accuracy **48,2%** trên tập test.  
4. Khai phá **19 luật kết hợp** Apriori giữa các tag.  
5. Xây dựng **hệ thống gợi ý đa phương tiện** với input **ảnh + mô tả**, output danh sách game, có giao diện Streamlit.

Sản phẩm đáp ứng yêu cầu đồ án: mã nguồn `.py`, bảng số liệu, biểu đồ và hướng dẫn chụp màn hình kết quả trên app.

### 10.2. Hướng phát triển

| Hướng | Mô tả |
|-------|--------|
| Đặc trưng ảnh | ResNet / CLIP embedding |
| Đặc trưng text | PhoBERT / Sentence-Transformers (hỗ trợ tiếng Việt) |
| Gợi ý | Kết hợp collaborative filtering (lịch sử người dùng) |
| Đánh giá | Precision@K, nghiệm thu người dùng |
| Sản phẩm | API REST, tích hợp cửa hàng game |

---

## TÀI LIỆU THAM KHẢO

1. Han, J., Kamber, M., Pei, J. — *Data Mining: Concepts and Techniques*, 3rd ed.  
2. Ricci, F., Rokach, L., Shapira, B. — *Recommender Systems Handbook*.  
3. Pedregosa, F. et al. — *Scikit-learn: Machine Learning in Python*, JMLR 2011.  
4. Steam Games Dataset — Kaggle / nguồn tổng hợp Steam Store metadata.  
5. Documentation: scikit-learn, mlxtend, OpenCV, Streamlit.

---

## PHỤ LỤC

### Phụ lục A — Cấu trúc mã nguồn

```
CK_KPDL/
├── main.py                 # Pipeline K-Means, KNN, Apriori
├── app.py                  # Giao diện Streamlit
├── src/
│   ├── preprocess.py
│   ├── clustering.py
│   ├── classification.py
│   ├── association.py
│   ├── recommend.py
│   └── report_views.py
├── scripts/
│   ├── prepare_steam_dataset.py
│   └── download_steam_images.py
└── data/
    ├── raw/games.csv
    ├── screenshots/*.jpg
    └── processed/
```

### Phụ lục B — Lệnh chạy

```bash
python scripts/prepare_steam_dataset.py --limit 10000
python scripts/download_steam_images.py --limit 10000
python -m src.preprocess --csv data/raw/games.csv
python main.py --skip-preprocess
streamlit run app.py
```

### Phụ lục C — Danh sách hình ảnh cần chèn vào báo cáo Word

| Mã hình | Nội dung | Nguồn |
|---------|----------|--------|
| Hình 3.1 | Ví dụ screenshot dataset | `data/screenshots/` |
| Hình 4.1 | Bảng thống kê + tiền xử lý | App tab Kết quả, mục 1 |
| Hình 5.1 | Biểu đồ K-Means | App tab Kết quả, mục 2 |
| Hình 5.2 | Bảng game trong cụm | App, dropdown cụm |
| Hình 6.1 | Confusion matrix KNN | App tab Kết quả, mục 3 |
| Hình 6.2 | Bảng F1 theo thể loại | App tab Kết quả, mục 3 |
| Hình 7.1 | Bảng luật Apriori | App tab Kết quả, mục 4 |
| Hình 7.2 | Biểu đồ Lift | App tab Kết quả, mục 4 |
| Hình 8.1 | Demo gợi ý (input ảnh+mô tả, output) | App tab Gợi ý sản phẩm |

### Phụ lục D — Cam kết nhóm

[Nhóm ký tên / xác nhận đã tự thực hiện và trích dẫn nguồn dữ liệu.]

---

*Báo cáo soạn từ số liệu chạy thực tế trên project CK_KPDL. Khi chuyển sang Word: font Times New Roman 13pt, giãn dòng 1,5, lề 2,5 cm; chèn hình → đạt ≥ 30 trang.*
