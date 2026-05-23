"""
De 14 — Giao dien: goi y da phuong tien + ket qua thuat toan (bang, bieu do).
Chay: streamlit run app.py
"""
from __future__ import annotations

import base64
import html
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import report_views as rv

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
SHOTS = ROOT / "data" / "screenshots"

CARD_CSS = """
<style>
.result-card {
    display: flex; flex-direction: row; align-items: stretch;
    border: 1px solid rgba(49, 51, 63, 0.35); border-radius: 10px;
    margin-bottom: 1rem; overflow: hidden; min-height: 240px;
}
.result-card-img { width: min(32vw, 420px); min-width: 200px; flex-shrink: 0; display: flex; }
.result-card-img img {
    width: 100%; height: 100%; min-height: 240px;
    object-fit: cover; object-position: center; display: block;
}
.result-card-img .no-img {
    width: 100%; min-height: 240px; display: flex; align-items: center;
    justify-content: center; background: rgba(128,128,128,0.15); color: #888;
}
.result-card-body { flex: 1; padding: 1.1rem 1.4rem; display: flex; flex-direction: column; justify-content: center; }
.result-card-body h3 { margin: 0 0 0.35rem 0; }
.result-card-body .meta { color: #888; font-size: 0.85rem; }
.result-card-body .score { font-size: 1.1rem; font-weight: 600; color: #1f77b4; }
</style>
"""


def screenshot_path(game_id: int) -> Path | None:
    p = SHOTS / f"{int(game_id)}.jpg"
    return p if p.exists() else None


@st.cache_resource
def get_engine(image_weight: float):
    from src.recommend import MultimodalRecommender

    return MultimodalRecommender(image_weight=image_weight)


@st.cache_data(show_spinner="Dang tinh KNN...")
def cached_knn():
    from src.classification import run_knn

    return run_knn()


@st.cache_data(show_spinner="Dang tinh K-Means...")
def cached_kmeans():
    from src.clustering import run_kmeans

    return run_kmeans(n_clusters=8)


def pil_to_rgb(uploaded) -> np.ndarray:
    return np.array(Image.open(uploaded).convert("RGB"))


def resolve_input_image(uploaded, demo_img: str):
    if uploaded is not None:
        return pil_to_rgb(uploaded), uploaded
    if demo_img and Path(demo_img).exists():
        return np.array(Image.open(demo_img).convert("RGB")), demo_img
    return None, None


def show_result_card(row: pd.Series, rank: int):
    sp = screenshot_path(row["game_id"])
    img_block = (
        f'<img src="data:image/jpeg;base64,{base64.b64encode(sp.read_bytes()).decode()}" />'
        if sp
        else '<div class="no-img">Chua co anh</div>'
    )
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-card-img">{img_block}</div>
            <div class="result-card-body">
                <h3>#{rank} — {html.escape(str(row['name']))}</h3>
                <div class="meta">Steam ID: {html.escape(str(row['game_id']))}</div>
                <p>{html.escape(str(row['genres']))}</p>
                <div class="score">Do tuong dong: {float(row['score']):.3f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_demo(top_n: int, img_weight: float, demo_img: str):
    if not (PROC / "tfidf_vectorizer.joblib").exists():
        st.error("Thieu vectorizer. Chay: `python -m src.preprocess --csv data/raw/games.csv`")
        return
    st.subheader("San pham — Goi y da phuong tien")
    st.caption("Input: anh man hinh choi + mo ta → Output: danh sach game (full width)")

    uploaded = st.file_uploader("Upload anh screenshot", type=["jpg", "jpeg", "png", "webp"])
    img_rgb, img_display = resolve_input_image(uploaded, demo_img)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Anh dau vao (chup man hinh muc nay cho bao cao)**")
        if img_display is not None:
            st.image(img_display, use_container_width=True)
        else:
            st.info("Upload anh hoac tai mau sidebar.")
    with c2:
        description = st.text_area("Mo ta tro choi", height=220, value=st.session_state.get("demo_desc", ""))

    run = st.button("Goi y game", type="primary", use_container_width=True)
    st.divider()
    st.subheader("OUTPUT — Game goi y")

    if not run:
        st.info("Bam **Goi y game** de xem ket qua.")
        return
    if img_rgb is None:
        st.warning("Can co anh input.")
        return
    if not str(description).strip():
        st.warning("Can nhap mo ta.")
        return

    engine = get_engine(img_weight)
    with st.spinner("Dang tim game..."):
        results = engine.recommend_from_inputs(img_rgb, description, top_n=int(top_n))

    st.success(f"{len(results)} game goi y")
    st.dataframe(
        results.rename(
            columns={
                "game_id": "ID",
                "name": "Ten",
                "genres": "The loai",
                "score": "Diem tuong dong",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("##### The goi y (chup man hinh day du cho bao cao)")
    for i, (_, row) in enumerate(results.iterrows(), 1):
        show_result_card(row, i)


def page_results():
    st.subheader("Bang so lieu & bieu do thuat toan")
    st.caption("Dung cho bao cao — chup man hinh tung muc ben duoi.")

    if not (PROC / "games_with_clusters.csv").exists() or not (PROC / "association_rules.csv").exists():
        st.warning("Chua co ket qua. Bam **Chay phan tich** o sidebar (hoac `python main.py --skip-preprocess`).")
        return

    st.markdown("### 1. Du lieu & tien xu ly")
    st.dataframe(rv.dataset_stats_table(), use_container_width=True, hide_index=True)
    st.dataframe(rv.preprocess_summary_table(), use_container_width=True, hide_index=True)

    st.markdown("### 2. K-Means (phan cum)")
    km = cached_kmeans()
    st.dataframe(rv.kmeans_metrics_table(km), use_container_width=True, hide_index=True)
    st.pyplot(rv.cluster_distribution_chart())
    st.caption("Chup: bieu do cot phan bo cum + bang chi so phia tren.")
    cid = st.selectbox("Xem game trong cum", sorted(km["samples_per_cluster"].keys()))
    st.dataframe(rv.cluster_samples_table(int(cid)), use_container_width=True, hide_index=True)

    st.markdown("### 3. KNN (phan lop the loai)")
    knn = cached_knn()
    st.dataframe(rv.knn_summary_table(knn), use_container_width=True, hide_index=True)
    st.dataframe(rv.knn_per_class_table(knn), use_container_width=True, hide_index=True)
    st.pyplot(rv.confusion_matrix_figure(knn))
    st.caption("Chup: bang F1/accuracy + heatmap confusion matrix.")

    st.markdown("### 4. Luat ket hop (Apriori)")
    rules = rv.apriori_rules_table(15)
    st.dataframe(rules, use_container_width=True, hide_index=True)
    st.pyplot(rv.apriori_lift_chart(10))
    st.caption("Chup: bang top luat + bieu do Lift.")


def page_screenshot_guide():
    st.subheader("Chup man hinh gi cho bao cao?")
    st.markdown(
        """
**Anh chup man hinh (screenshot)** = chup **man hinh app/web** khi chay demo, **khong** phai file `.jpg` trong `data/screenshots/`.

### Bat buoc (4–6 anh)

| STT | Chup cai gi | Tab trong app |
|-----|-------------|---------------|
| 1 | **Demo goi y** — co anh input + mo ta + bang ket qua + 2–3 the game | *Goi y san pham* |
| 2 | **Bang thong ke dataset** + bang tien xu ly | *Ket qua thuat toan* — muc 1 |
| 3 | **Bieu do K-Means** (cot so game/cum) + bang Silhouette | *Ket qua thuat toan* — muc 2 |
| 4 | **Bang KNN** (Accuracy, F1) + **Confusion matrix** | *Ket qua thuat toan* — muc 3 |
| 5 | **Bang Apriori** (support, confidence, lift) + bieu do Lift | *Ket qua thuat toan* — muc 4 |

### Nen co them (1–2 anh)

- **Vi du anh gameplay** trong dataset: mo `data/screenshots/570.jpg` (Dota 2) — chen vao muc *Gioi thieu du lieu*, khong can chup app.
- **So do luong** (co trong `HUONG_DAN.md` mermaid) — ve lai bang Word/PowerPoint.

### Khong can chup

- Toan bo danh sach 10.000 game trong CSV.
- Terminal khi download anh (chi ghi mo trong bao cao).

### Cach chup nhanh (Windows)

`Win + Shift + S` → chon vung → dan vao Word voi `Ctrl + V`.

Truoc khi chup tab *Ket qua thuat toan*, chay `python main.py --skip-preprocess` neu chua co du lieu.
        """
    )
    st.markdown("##### Vi du anh gameplay trong dataset (chen bao cao, khong phai screenshot app)")
    ex_cols = st.columns(3)
    for col, gid, title in zip(ex_cols, [570, 730, 400], ["Dota 2", "CS2", "Portal"]):
        sp = screenshot_path(gid)
        with col:
            st.caption(title)
            if sp:
                st.image(str(sp), use_container_width=True)


def main():
    st.set_page_config(page_title="De 14 - Game", page_icon="🎮", layout="wide")
    st.markdown(CARD_CSS, unsafe_allow_html=True)

    if not (PROC / "games_clean.csv").exists():
        st.error("Chua co du lieu. Chay: `python -m src.preprocess --csv data/raw/games.csv`")
        st.stop()

    st.sidebar.header("Dieu khien")
    top_n = st.sidebar.slider("So game goi y", 3, 15, 8)
    img_weight = st.sidebar.slider("Trong so anh", 0.0, 1.0, 0.45, 0.05)

    if st.sidebar.button("Chay phan tich (K-Means, KNN, Apriori)"):
        with st.sidebar.spinner("Dang chay..."):
            r = subprocess.run(
                [sys.executable, str(ROOT / "main.py"), "--skip-preprocess"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
        if r.returncode == 0:
            st.sidebar.success("Xong! Vao tab Ket qua.")
            st.cache_data.clear()
        else:
            st.sidebar.error((r.stderr or r.stdout)[:500])

    with st.sidebar.expander("Mau nhanh"):
        ex_id = st.number_input("game_id", value=570)
        if st.button("Tai mau"):
            df = pd.read_csv(PROC / "games_clean.csv")
            row = df[df["game_id"] == int(ex_id)]
            if not row.empty:
                st.session_state["demo_img"] = str(screenshot_path(int(ex_id)) or "")
                st.session_state["demo_desc"] = str(row.iloc[0].get("description", ""))

    tab_demo, tab_results, tab_guide = st.tabs(
        ["Goi y san pham", "Ket qua thuat toan", "Huong dan chup anh"]
    )
    with tab_demo:
        page_demo(top_n, img_weight, st.session_state.get("demo_img", ""))
    with tab_results:
        page_results()
    with tab_guide:
        page_screenshot_guide()


if __name__ == "__main__":
    main()
