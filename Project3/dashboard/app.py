"""
Streamlit dashboard chính.
Chạy bằng: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pipeline import (
    init_db, load_latest, load_price_history,
    get_keywords, get_sources, get_snapshot_dates
)
from analysis import (
    segment_analysis, detect_fake_sales, price_sweet_spot,
    official_vs_normal, value_ranking, brand_market_share, quick_stats
)

# ── Cấu hình trang ──────────────────────────
st.set_page_config(
    page_title="VN Price Intelligence",
    page_icon="🛒",
    layout="wide",
)

st.title("🛒 VN E-commerce Price Intelligence")
st.caption("Theo dõi giá & phân tích thị trường Shopee / Tiki theo thời gian thực")

# ── Khởi tạo DB ─────────────────────────────
init_db()

# ── Sidebar bộ lọc ──────────────────────────
st.sidebar.header("⚙️ Bộ lọc")

keywords   = get_keywords()
sources    = get_sources()
snap_dates = get_snapshot_dates()

if not keywords:
    st.warning("⚠️ Chưa có dữ liệu. Chạy `python run.py` trước.")
    st.stop()

selected_keywords = st.sidebar.multiselect(
    "Keyword:", keywords,
    default=keywords[:3] if len(keywords) >= 3 else keywords
)
selected_sources = st.sidebar.multiselect(
    "Nguồn dữ liệu:", sources or ["shopee", "tiki"],
    default=sources
)
price_range = st.sidebar.slider(
    "Khoảng giá (nghìn đồng):",
    min_value=0, max_value=50_000, value=(0, 20_000), step=500
)

# ── Load dữ liệu ────────────────────────────
@st.cache_data(ttl=300)
def _load(keywords, sources, price_min, price_max):
    frames = []
    for kw in keywords:
        for src in sources:
            df = load_latest(keyword=kw, source=src)
            if not df.empty:
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["item_id", "source"])
    return out[(out["price"] >= price_min) & (out["price"] <= price_max)]

df = _load(
    selected_keywords or keywords,
    selected_sources or sources,
    price_range[0], price_range[1],
)

if df.empty:
    st.error("Không có dữ liệu khớp bộ lọc. Thử mở rộng khoảng giá hoặc chọn thêm keyword.")
    st.stop()

# Enrich price_segment nếu chưa có
if "price_segment" not in df.columns:
    bins   = [0, 500, 2_000, 5_000, 10_000, 20_000, float("inf")]
    labels = ["Dưới 500k", "500k-2tr", "2-5tr", "5-10tr", "10-20tr", "Trên 20tr"]
    df["price_segment"] = pd.cut(df["price"], bins=bins, labels=labels)

# ── Quick stats ──────────────────────────────
stats = quick_stats(df)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Tổng sản phẩm",  f"{stats.get('tong_san_pham', 0):,}")
c2.metric("Giá trung bình", f"{stats.get('gia_tb', 0):,.0f}k")
c3.metric("Tổng lượt bán",  f"{stats.get('tong_luot_ban', 0):,}")
c4.metric("Rating TB",       f"{stats.get('rating_tb', 0):.2f} ⭐")
c5.metric("Official Shop",  f"{stats.get('pct_official', 0):.1f}%")

st.markdown("---")

# ── Tabs ────────────────────────────────────
tabs = st.tabs([
    "📊 Phân Khúc Giá",
    "🏆 Value Ranking",
    "⚠️ Flash Sale Ảo",
    "📈 Theo Dõi Giá",
    "🏷️ Brand Share",
    "🏪 Official vs Thường",
])

# ── Tab 1: Phân khúc giá ────────────────────
with tabs[0]:
    st.subheader("Phân bổ listing & doanh số theo phân khúc giá")
    seg_df = segment_analysis(df)

    if not seg_df.empty:
        col1, col2 = st.columns(2)

        with col1:
            fig = px.bar(
                seg_df, x="price_segment",
                y=["listing_pct", "sales_pct"],
                barmode="group", template="plotly_dark",
                labels={"value": "%", "variable": ""},
                color_discrete_map={"listing_pct": "#4C9BE8", "sales_pct": "#F4C542"},
                title="% Listing vs % Doanh Số",
            )
            fig.for_each_trace(lambda t: t.update(
                name="% Listing"   if t.name == "listing_pct" else "% Doanh số"
            ))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.bar(
                seg_df, x="price_segment", y="sd_gap",
                color="sd_gap", color_continuous_scale="RdYlGn_r",
                template="plotly_dark",
                title="Supply-Demand Gap (+ = oversupplied)",
                labels={"sd_gap": "Listing% − Sales%"},
            )
            fig2.add_hline(y=0, line_dash="dash", line_color="white")
            st.plotly_chart(fig2, use_container_width=True)

        st.dataframe(seg_df, use_container_width=True)

        st.subheader("💰 Khoảng giá bán chạy nhất")
        sweet = price_sweet_spot(df)
        if not sweet.empty:
            fig3 = px.bar(
                sweet.head(10), x="price_label", y="tong_ban",
                color="tong_ban", color_continuous_scale="Blues",
                template="plotly_dark",
                labels={"tong_ban": "Tổng lượt bán", "price_label": "Khoảng giá"},
            )
            st.plotly_chart(fig3, use_container_width=True)


# ── Tab 2: Value Ranking ────────────────────
with tabs[1]:
    st.subheader("🏆 Top sản phẩm đáng mua nhất")
    st.caption("Score = 40% Rating + 35% Doanh số + 25% Giá thấp")

    top_n = st.slider("Số sản phẩm:", 5, 50, 20, key="top_n")
    vr_df = value_ranking(df, top_n=top_n)

    if not vr_df.empty:
        fig = px.scatter(
            vr_df, x="price", y="rating", size="sold",
            color="value_score", hover_name="name",
            color_continuous_scale="Viridis",
            template="plotly_dark", size_max=40,
            labels={
                "price": "Giá (nghìn đồng)", "rating": "Rating",
                "sold": "Lượt bán", "value_score": "Value Score",
            },
            title="Bubble Chart: Giá vs Rating vs Lượt bán",
        )
        st.plotly_chart(fig, use_container_width=True)

        display_cols = [c for c in ["name", "price", "rating", "sold", "value_score", "shop_name"]
                        if c in vr_df.columns]
        st.dataframe(
            vr_df[display_cols].style.background_gradient(subset=["value_score"], cmap="YlGn"),
            use_container_width=True,
        )


# ── Tab 3: Flash Sale Ảo ────────────────────
with tabs[2]:
    st.subheader("⚠️ Phát hiện Flash Sale có dấu hiệu bất thường")
    st.caption("Sản phẩm có chênh lệch giá min/max lớn — dấu hiệu 'giá gạch chân' marketing.")

    threshold = st.slider("Ngưỡng chênh lệch (%)", 10, 80, 30, key="threshold")
    fake_df = detect_fake_sales(df, threshold_pct=threshold)

    if not fake_df.empty:
        fig = px.bar(
            fake_df.head(20), x="price_spread_pct", y="name",
            orientation="h", template="plotly_dark",
            color="price_spread_pct", color_continuous_scale="Reds",
            labels={"price_spread_pct": "Chênh lệch (%)", "name": ""},
            title=f"Top sản phẩm chênh lệch giá > {threshold}%",
        )
        fig.update_layout(height=500, yaxis=dict(tickfont=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(fake_df, use_container_width=True)
    else:
        st.success(f"Không tìm thấy sản phẩm chênh lệch > {threshold}%")


# ── Tab 4: Theo dõi giá theo thời gian ──────
with tabs[3]:
    st.subheader("📈 Lịch sử biến động giá theo sản phẩm")

    product_options = df[["item_id", "name", "source"]].drop_duplicates("item_id")
    product_map = {
        f"{row['name'][:60]} [{row['source']}]": (row["item_id"], row["source"])
        for _, row in product_options.iterrows()
    }
    selected_product = st.selectbox("Chọn sản phẩm:", list(product_map.keys()))

    if selected_product:
        item_id, source = product_map[selected_product]
        history = load_price_history(item_id, source=source)

        if history.empty or len(history) < 2:
            st.info("Chưa đủ lịch sử. Cần chạy scraper ít nhất 2 ngày để thấy biến động.")
        else:
            col1, col2 = st.columns(2)
            with col1:
                fig = px.line(
                    history, x="scraped_at", y="price",
                    template="plotly_dark", markers=True,
                    title="Biến động giá theo thời gian",
                    labels={"price": "Giá (nghìn đồng)", "scraped_at": "Ngày"},
                )
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                fig2 = px.line(
                    history, x="scraped_at", y="sold",
                    template="plotly_dark", markers=True,
                    color_discrete_sequence=["#F4C542"],
                    title="Lượt bán tích lũy theo thời gian",
                    labels={"sold": "Lượt bán", "scraped_at": "Ngày"},
                )
                st.plotly_chart(fig2, use_container_width=True)

            st.dataframe(
                history.sort_values("scraped_at", ascending=False),
                use_container_width=True
            )


# ── Tab 5: Brand Share ───────────────────────
with tabs[4]:
    st.subheader("🏷️ Thị phần theo Brand")
    brand_df = brand_market_share(df, top_n=15)

    if brand_df.empty:
        st.info("Không có dữ liệu brand. Dataset cần cột 'brand' được điền đầy đủ.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(
                brand_df, names="brand", values="sales_share",
                template="plotly_dark", hole=0.4,
                title="Thị phần doanh số theo Brand",
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig2 = px.bar(
                brand_df, x="brand", y=["listing_share", "sales_share"],
                barmode="group", template="plotly_dark",
                title="Listing Share vs Sales Share",
                labels={"value": "%", "variable": ""},
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.dataframe(brand_df, use_container_width=True)


# ── Tab 6: Official vs Thường ────────────────
with tabs[5]:
    st.subheader("🏪 Official Shop vs Shop Thường")
    ov_df = official_vs_normal(df)

    if not ov_df.empty:
        for metric, label in [
            ("gia_tb",         "Giá TB (nghìn đồng)"),
            ("rating_tb",      "Rating TB"),
            ("ban_trung_binh", "Lượt bán TB"),
        ]:
            fig = px.bar(
                ov_df, x="shop_type", y=metric,
                color="shop_type", template="plotly_dark",
                title=label,
                color_discrete_map={
                    "Official Shop": "#4C9BE8",
                    "Shop thường":  "#F4C542",
                },
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(ov_df, use_container_width=True)


# ── Footer ───────────────────────────────────
st.markdown("---")
st.caption(
    f"Dữ liệu: {stats.get('tong_san_pham', 0):,} sản phẩm | "
    f"Nguồn: {', '.join(selected_sources or sources)} | "
    f"Cập nhật: {snap_dates[0] if snap_dates else 'N/A'}"
)