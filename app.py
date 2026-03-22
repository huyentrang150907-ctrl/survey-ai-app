"""
Streamlit app: phân cụm câu trả lời khảo sát bằng vector giả + KMeans,
tóm tắt mỗi cụm bằng liệt kê mẫu (không gọi API).
"""

from __future__ import annotations

import io
import random
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans

MAX_CLUSTER_SAMPLES = 20


def load_excel(uploaded: Any) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(uploaded.getvalue()), engine="openpyxl")


def text_series_from_column(df: pd.DataFrame, col: str) -> pd.Series:
    s = df[col].astype(str)
    s = s.replace({"nan": "", "None": ""})
    return s.str.strip()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Vector giả (random) — thay cho API embeddings."""
    embeddings: list[list[float]] = []
    for _text in texts:
        embeddings.append([random.random() for _ in range(10)])
    return embeddings


def cluster_summary(samples: list[str]) -> str:
    """Liệt kê rút gọn tối đa 20 dòng mẫu trong cụm."""
    lines: list[str] = []
    for i, t in enumerate(samples[:MAX_CLUSTER_SAMPLES], 1):
        snippet = (t[:400] + "…") if len(t) > 400 else t
        lines.append(f"{i}. {snippet}")
    return "**Tóm tắt cụm** (mẫu tối đa 20 dòng):\n\n" + "\n\n".join(lines)


def main() -> None:
    st.set_page_config(page_title="Phân cụm khảo sát", layout="wide")
    st.title("Phân cụm câu trả lời khảo sát (KMeans)")
    st.caption(
        "Upload Excel → chọn cột text → vector giả + KMeans → bảng kết quả → tóm tắt từng cụm (cục bộ)."
    )

    uploaded = st.file_uploader("Chọn file Excel (.xlsx)", type=["xlsx"])

    if not uploaded:
        st.info("Vui lòng upload file `.xlsx` để bắt đầu.")
        return

    try:
        df = load_excel(uploaded)
    except Exception as e:
        st.error(f"Không đọc được file Excel: {e}")
        return

    if df.empty:
        st.warning("File không có dữ liệu.")
        return

    st.success(f"Đã tải **{len(df)}** dòng, **{len(df.columns)}** cột.")

    col_name = st.selectbox("Chọn cột chứa câu trả lời (text)", options=list(df.columns))

    texts_raw = text_series_from_column(df, col_name)
    mask_nonempty = texts_raw.str.len() > 0
    n_empty = int((~mask_nonempty).sum())
    if n_empty:
        st.warning(f"Có **{n_empty}** ô trống — sẽ bỏ qua.")

    texts = texts_raw[mask_nonempty].tolist()
    if not texts:
        st.error("Không có dòng text hợp lệ trong cột đã chọn.")
        return

    if len(texts) < 2:
        st.error("Cần ít nhất **2** dòng text để phân cụm.")
        return

    max_k = min(20, len(texts))
    default_k = min(5, max_k)
    n_clusters = st.slider(
        "Số cụm (KMeans)",
        min_value=2,
        max_value=max_k,
        value=default_k,
        step=1,
    )

    if st.button("Chạy phân cụm + tóm tắt", type="primary"):
        try:
            with st.spinner("Đang tạo vector & phân cụm..."):
                embeddings = embed_texts(texts)
                X = np.array(embeddings, dtype=np.float64)
                km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                labels = km.fit_predict(X)
        except Exception as e:
            st.error(f"Lỗi phân cụm: {e}")
            return

        result = pd.DataFrame({"text": texts, "cluster": labels})
        st.subheader("Bảng kết quả (text + cluster)")
        st.dataframe(result, use_container_width=True, height=400)

        csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Tải CSV kết quả",
            data=csv_bytes,
            file_name="cluster_results.csv",
            mime="text/csv",
        )

        st.subheader("Tóm tắt từng cụm (tối đa 20 dòng / cụm)")
        summaries: dict[int, str] = {}
        for cid in sorted(result["cluster"].unique()):
            subset = result.loc[result["cluster"] == cid, "text"].head(MAX_CLUSTER_SAMPLES)
            summaries[cid] = cluster_summary(subset.tolist())

        for cid in sorted(summaries.keys()):
            with st.expander(f"Cụm **{cid}** — tóm tắt", expanded=True):
                st.markdown(summaries[cid])


if __name__ == "__main__":
    main()
