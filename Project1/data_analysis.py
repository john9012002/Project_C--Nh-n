"""
Dashboard Phân Tích BĐS TP.HCM — Streamlit
============================================
Cài đặt:
    pip install streamlit pandas plotly watchdog openpyxl

Chạy:
    streamlit run bds_dashboard.py

Tự động reload khi file data_bds.csv thay đổi (crawl thêm data)
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import re
from pathlib import Path
from datetime import datetime

# ══════════════════════════════════════════════════════════════
#  CẤU HÌNH TRANG
# ══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="BĐS TP.HCM Dashboard",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS tuỳ chỉnh
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    .metric-card {
        background: #1a1f2e;
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 8px;
    }
    .metric-val { font-size: 28px; font-weight: 800; color: #f0a500; }
    .metric-label { font-size: 12px; color: #718096; margin-top: 4px; text-transform: uppercase; letter-spacing: 1px; }
    .insight-box {
        background: #1a1f2e;
        border-left: 3px solid #f0a500;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 6px 0;
        font-size: 14px;
    }
    h1 { color: #f0a500 !important; }
    .stSelectbox label, .stMultiSelect label { color: #a0aec0 !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  ĐỌC & LÀM SẠCH DỮ LIỆU
# ══════════════════════════════════════════════════════════════

DATA_FILE = "data_bds.csv"

@st.cache_data(ttl=30)  # Cache 30 giây → tự reload khi data thay đổi
def load_data(filepath: str) -> pd.DataFrame:
    """Đọc và làm sạch dữ liệu BĐS"""
    path = Path(filepath)
    if not path.exists():
        st.error(f"❌ Không tìm thấy file: {filepath}")
        st.stop()

    df = pd.read_csv(filepath, encoding="utf-8-sig")

    # ── Clean giá ──
    def parse_gia_ty(s):
        if pd.isna(s): return np.nan
        s = str(s).replace(",", ".").replace(" ", "").lower()
        s = re.sub(r"[~]", "", s)
        if "tỷ" in s:
            m = re.search(r"([\d.]+)", s)
            return float(m.group(1)) if m else np.nan
        if "triệu" in s and "/m" not in s:
            m = re.search(r"([\d.]+)", s)
            return float(m.group(1)) / 1000 if m else np.nan
        return np.nan

    def parse_dientich(s):
        if pd.isna(s): return np.nan
        m = re.search(r"([\d,.]+)", str(s).replace(",", "."))
        return float(m.group(1)) if m else np.nan

    def parse_gia_m2(s):
        if pd.isna(s): return np.nan
        s = str(s).replace(",", ".").replace("~", "").lower()
        if "triệu/m" in s:
            m = re.search(r"([\d.]+)", s)
            return float(m.group(1)) if m else np.nan
        return np.nan

    df["gia_ty"]       = df["Mức giá"].apply(parse_gia_ty)
    df["dien_tich_m2"] = df["Diện tích"].apply(parse_dientich)
    df["gia_m2_trieu"] = df["Giá/m²"].apply(parse_gia_m2)

    # Chuẩn hoá loại hình
    df["Loại hình"] = df["Loại hình"].replace({
        "Căn hộ": "Căn hộ chung cư",
        "Đất nền": "Đất",
        "Biệt thự": "Biệt thự/Liền kề",
    })

    # Tách quận từ địa chỉ nếu cột Quận bị thiếu
    def extract_quan(row):
        if pd.notna(row.get("Quận")): return row["Quận"]
        addr = str(row.get("Địa chỉ", ""))
        m = re.search(r"(Quận \d+|Bình Thạnh|Tân Bình|Phú Nhuận|Thủ Đức|Gò Vấp)", addr)
        return m.group(1) if m else np.nan

    df["quan_clean"] = df.apply(extract_quan, axis=1)

    # Khoảng giá
    bins   = [0, 2, 5, 10, 20, 50, 9999]
    labels = ["< 2 tỷ", "2–5 tỷ", "5–10 tỷ", "10–20 tỷ", "20–50 tỷ", "> 50 tỷ"]
    df["khoang_gia"] = pd.cut(df["gia_ty"], bins=bins, labels=labels)

    return df


def get_file_mtime(filepath: str) -> float:
    """Lấy thời gian sửa đổi file để detect khi data thay đổi"""
    p = Path(filepath)
    return p.stat().st_mtime if p.exists() else 0


# ══════════════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════════════

# Tự động reload khi file thay đổi
mtime = get_file_mtime(DATA_FILE)
df_full = load_data(DATA_FILE)

# ══════════════════════════════════════════════════════════════
#  SIDEBAR — BỘ LỌC
# ══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🔍 Bộ lọc")
    st.markdown("---")

    # Loại hình
    all_loai = sorted(df_full["Loại hình"].dropna().unique().tolist())
    sel_loai = st.multiselect(
        "Loại hình BĐS",
        options=all_loai,
        default=all_loai,
    )

    # Quận
    all_quan = sorted(df_full["quan_clean"].dropna().unique().tolist())
    sel_quan = st.multiselect(
        "Quận / Khu vực",
        options=all_quan,
        default=all_quan,
    )

    # Khoảng giá
    gia_min_val = float(df_full["gia_ty"].min(skipna=True))
    gia_max_val = float(df_full["gia_ty"].max(skipna=True))
    gia_range = st.slider(
        "Khoảng giá (tỷ đồng)",
        min_value=gia_min_val,
        max_value=gia_max_val,
        value=(gia_min_val, gia_max_val),
        step=0.5,
    )

    # Diện tích
    dt_min = float(df_full["dien_tich_m2"].min(skipna=True))
    dt_max = float(df_full["dien_tich_m2"].max(skipna=True))
    dt_range = st.slider(
        "Diện tích (m²)",
        min_value=dt_min,
        max_value=dt_max,
        value=(dt_min, dt_max),
        step=5.0,
    )

    st.markdown("---")

    # Nút refresh thủ công
    if st.button("🔄 Tải lại dữ liệu", width='stretch'):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.caption(f"📁 File: `{DATA_FILE}`")
    st.caption(f"⏰ Cập nhật: {datetime.fromtimestamp(mtime).strftime('%d/%m/%Y %H:%M:%S')}")
    st.caption(f"📊 Tổng: **{len(df_full)}** tin đăng")


# ══════════════════════════════════════════════════════════════
#  ÁP DỤNG BỘ LỌC
# ══════════════════════════════════════════════════════════════

mask = pd.Series([True] * len(df_full), index=df_full.index)

if sel_loai:
    mask &= df_full["Loại hình"].isin(sel_loai)

if sel_quan:
    mask &= df_full["quan_clean"].isin(sel_quan)

mask &= (
    df_full["gia_ty"].isna() |
    ((df_full["gia_ty"] >= gia_range[0]) & (df_full["gia_ty"] <= gia_range[1]))
)
mask &= (
    df_full["dien_tich_m2"].isna() |
    ((df_full["dien_tich_m2"] >= dt_range[0]) & (df_full["dien_tich_m2"] <= dt_range[1]))
)

df = df_full[mask].copy()


# ══════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════

st.markdown("# 🏠 Phân Tích Thị Trường BĐS TP. Hồ Chí Minh")
st.markdown(f"Hiển thị **{len(df)}** / {len(df_full)} tin đăng sau lọc")
st.markdown("---")


# ══════════════════════════════════════════════════════════════
#  KPI CARDS
# ══════════════════════════════════════════════════════════════

gia_valid = df["gia_ty"].dropna()
dt_valid  = df["dien_tich_m2"].dropna()

col1, col2, col3, col4, col5, col6 = st.columns(6)
kpis = [
    (col1, "🏠 Tổng tin",        f"{len(df)}",                             "tin đăng"),
    (col2, "💰 Giá TB",          f"{gia_valid.mean():.1f} tỷ" if len(gia_valid) else "—", "trung bình"),
    (col3, "📉 Giá thấp nhất",   f"{gia_valid.min():.2f} tỷ" if len(gia_valid) else "—", ""),
    (col4, "📈 Giá cao nhất",    f"{gia_valid.max():.1f} tỷ" if len(gia_valid) else "—", ""),
    (col5, "📐 Diện tích TB",    f"{dt_valid.mean():.0f} m²" if len(dt_valid) else "—",  "trung bình"),
    (col6, "🏆 Giá median",      f"{gia_valid.median():.1f} tỷ" if len(gia_valid) else "—", "median"),
]
for col, label, val, sub in kpis:
    with col:
        st.metric(label=label, value=val, delta=sub if sub else None, delta_color="off")


# ══════════════════════════════════════════════════════════════
#  ROW 1: Phân phối giá + Cơ cấu loại hình
# ══════════════════════════════════════════════════════════════

st.markdown("### 📊 Tổng quan phân phối")
col_a, col_b = st.columns(2)

with col_a:
    khoang_counts = df["khoang_gia"].value_counts().reindex(
        ["< 2 tỷ", "2–5 tỷ", "5–10 tỷ", "10–20 tỷ", "20–50 tỷ", "> 50 tỷ"]
    ).fillna(0).reset_index()
    khoang_counts.columns = ["Khoảng giá", "Số tin"]

    fig_dist = px.bar(
        khoang_counts, x="Khoảng giá", y="Số tin",
        title="Phân phối khoảng giá",
        color="Số tin",
        color_continuous_scale=["#1a3a5c", "#f0a500"],
        text="Số tin",
    )
    fig_dist.update_traces(textposition="outside")
    fig_dist.update_layout(
        plot_bgcolor="#0f1117", paper_bgcolor="#1a1f2e",
        font_color="#a0aec0", showlegend=False,
        coloraxis_showscale=False,
        title_font_color="#f0a500",
    )
    st.plotly_chart(fig_dist, width='stretch')

with col_b:
    loai_counts = df["Loại hình"].value_counts().reset_index()
    loai_counts.columns = ["Loại hình", "Số tin"]

    fig_pie = px.pie(
        loai_counts, names="Loại hình", values="Số tin",
        title="Cơ cấu loại hình BĐS",
        color_discrete_sequence=px.colors.qualitative.Set2,
        hole=0.45,
    )
    fig_pie.update_layout(
        plot_bgcolor="#0f1117", paper_bgcolor="#1a1f2e",
        font_color="#a0aec0",
        title_font_color="#f0a500",
        legend=dict(bgcolor="#1a1f2e", bordercolor="#2d3748"),
    )
    st.plotly_chart(fig_pie, width='stretch')


# ══════════════════════════════════════════════════════════════
#  ROW 2: Giá theo loại hình + Giá theo quận
# ══════════════════════════════════════════════════════════════

st.markdown("### 💰 Phân tích giá")
col_c, col_d = st.columns(2)

with col_c:
    gia_loai = (
        df[df["gia_ty"].notna()]
        .groupby("Loại hình")["gia_ty"]
        .agg(["mean", "median", "min", "max", "count"])
        .reset_index()
        .sort_values("mean", ascending=True)
    )
    gia_loai.columns = ["Loại hình", "Trung bình", "Median", "Min", "Max", "Số tin"]

    fig_loai = go.Figure()
    fig_loai.add_trace(go.Bar(
        y=gia_loai["Loại hình"], x=gia_loai["Trung bình"],
        name="Trung bình", orientation="h",
        marker_color="#f0a500", opacity=0.9,
        text=gia_loai["Trung bình"].round(1).astype(str) + " tỷ",
        textposition="outside",
    ))
    fig_loai.add_trace(go.Bar(
        y=gia_loai["Loại hình"], x=gia_loai["Median"],
        name="Median", orientation="h",
        marker_color="#06d6a0", opacity=0.7,
    ))
    fig_loai.update_layout(
        title="Giá theo loại hình (tỷ đồng)",
        barmode="overlay",
        plot_bgcolor="#0f1117", paper_bgcolor="#1a1f2e",
        font_color="#a0aec0", title_font_color="#f0a500",
        legend=dict(bgcolor="#1a1f2e"),
        xaxis_title="Tỷ đồng",
    )
    st.plotly_chart(fig_loai, width='stretch')

with col_d:
    df_quan = df[df["gia_ty"].notna() & df["quan_clean"].notna()]
    gia_quan = (
        df_quan.groupby("quan_clean")["gia_ty"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"quan_clean": "Quận", "mean": "Giá TB", "count": "Số tin"})
        .sort_values("Giá TB", ascending=False)
        .head(12)
    )

    fig_quan = px.bar(
        gia_quan, x="Quận", y="Giá TB",
        title="Giá trung bình theo quận (tỷ đồng)",
        color="Giá TB",
        color_continuous_scale=["#1a3a5c", "#ef4565"],
        text=gia_quan["Giá TB"].round(1).astype(str) + " tỷ",
        hover_data={"Số tin": True},
    )
    fig_quan.update_traces(textposition="outside")
    fig_quan.update_layout(
        plot_bgcolor="#0f1117", paper_bgcolor="#1a1f2e",
        font_color="#a0aec0", title_font_color="#f0a500",
        coloraxis_showscale=False,
        xaxis_tickangle=-35,
    )
    st.plotly_chart(fig_quan, width='stretch')


# ══════════════════════════════════════════════════════════════
#  ROW 3: Scatter diện tích vs giá
# ══════════════════════════════════════════════════════════════

st.markdown("### 🔵 Tương quan Diện tích ↔ Giá bán")

df_scatter = df[df["gia_ty"].notna() & df["dien_tich_m2"].notna()].copy()
df_scatter["quan_label"] = df_scatter["quan_clean"].fillna("Không rõ")

fig_scatter = px.scatter(
    df_scatter,
    x="dien_tich_m2", y="gia_ty",
    color="Loại hình",
    size="gia_ty",
    size_max=25,
    hover_data={
        "Tiêu đề": True,
        "quan_label": True,
        "dien_tich_m2": ":.0f",
        "gia_ty": ":.2f",
    },
    labels={
        "dien_tich_m2": "Diện tích (m²)",
        "gia_ty": "Giá (tỷ đồng)",
        "quan_label": "Quận",
    },
    title="Scatter: Diện tích vs Giá (hover để xem chi tiết)",
    color_discrete_sequence=px.colors.qualitative.Set2,
)
# Thêm đường trendline
if len(df_scatter) > 5:
    fig_scatter.update_traces(marker=dict(opacity=0.75, line=dict(width=0.5, color='white')))

fig_scatter.update_layout(
    plot_bgcolor="#0f1117", paper_bgcolor="#1a1f2e",
    font_color="#a0aec0", title_font_color="#f0a500",
    legend=dict(bgcolor="#1a1f2e", bordercolor="#2d3748"),
    height=450,
)
st.plotly_chart(fig_scatter, width='stretch')


# ══════════════════════════════════════════════════════════════
#  ROW 4: Box plot giá theo quận
# ══════════════════════════════════════════════════════════════

st.markdown("### 📦 Phân phối giá theo quận (Box plot)")

df_box = df[df["gia_ty"].notna() & df["quan_clean"].notna()].copy()
# Chỉ lấy quận có ≥ 3 tin
quan_du_data = df_box["quan_clean"].value_counts()
quan_du_data = quan_du_data[quan_du_data >= 3].index.tolist()
df_box = df_box[df_box["quan_clean"].isin(quan_du_data)]

if len(df_box) > 0:
    order = df_box.groupby("quan_clean")["gia_ty"].median().sort_values(ascending=False).index.tolist()
    fig_box = px.box(
        df_box,
        x="quan_clean", y="gia_ty",
        color="quan_clean",
        category_orders={"quan_clean": order},
        labels={"quan_clean": "Quận", "gia_ty": "Giá (tỷ đồng)"},
        title="Phân phối giá theo quận (chỉ quận có ≥ 3 tin)",
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    fig_box.update_layout(
        plot_bgcolor="#0f1117", paper_bgcolor="#1a1f2e",
        font_color="#a0aec0", title_font_color="#f0a500",
        showlegend=False, height=400,
        xaxis_tickangle=-30,
    )
    st.plotly_chart(fig_box, width='stretch')


# ══════════════════════════════════════════════════════════════
#  ROW 5: Bản đồ tọa độ
# ══════════════════════════════════════════════════════════════

st.markdown("### 🗺️ Bản đồ phân bố tin đăng")

df_map = df[
    df["Latitude"].notna() & df["Longitude"].notna() &
    df["gia_ty"].notna() &
    (df["Latitude"].between(10.3, 11.2)) &   # Lọc tọa độ TPHCM hợp lệ
    (df["Longitude"].between(106.3, 107.1))
].copy()

if len(df_map) > 0:
    df_map["hover_text"] = (
        df_map["Tiêu đề"].str[:50] + "<br>" +
        "Giá: " + df_map["gia_ty"].astype(str) + " tỷ<br>" +
        "DT: " + df_map["dien_tich_m2"].fillna(0).astype(int).astype(str) + " m²<br>" +
        "Quận: " + df_map["quan_clean"].fillna("?")
    )

    fig_map = px.scatter_map(
        df_map,
        lat="Latitude", lon="Longitude",
        color="gia_ty",
        size="gia_ty",
        size_max=20,
        color_continuous_scale="YlOrRd",
        hover_name="Tiêu đề",
        hover_data={
            "gia_ty": ":.1f",
            "dien_tich_m2": ":.0f",
            "quan_clean": True,
            "Latitude": False,
            "Longitude": False,
        },
        labels={
            "gia_ty": "Giá (tỷ)",
            "dien_tich_m2": "DT (m²)",
            "quan_clean": "Quận",
        },
        map_style="carto-darkmatter",
        zoom=10,
        center={"lat": 10.78, "lon": 106.70},
        title=f"Bản đồ {len(df_map)} tin đăng tại TP.HCM",
        height=550,
    )
    fig_map.update_layout(
        paper_bgcolor="#1a1f2e",
        font_color="#a0aec0",
        title_font_color="#f0a500",
        coloraxis_colorbar=dict(
            title=dict(text="Giá (tỷ)", font=dict(color="#a0aec0")),
            tickfont=dict(color="#a0aec0"),
        ),
    )
    st.plotly_chart(fig_map, width='stretch')
else:
    st.info("Không có dữ liệu tọa độ hợp lệ cho bộ lọc hiện tại.")


# ══════════════════════════════════════════════════════════════
#  ROW 6: Bảng dữ liệu chi tiết
# ══════════════════════════════════════════════════════════════

st.markdown("### 📋 Bảng dữ liệu chi tiết")

show_cols = [
    "Tiêu đề", "Loại hình", "gia_ty", "dien_tich_m2",
    "gia_m2_trieu", "quan_clean", "Pháp lý", "Hướng nhà", "Số phòng ngủ",
]
available_cols = [c for c in show_cols if c in df.columns]

df_table = df[available_cols].copy()
df_table = df_table.rename(columns={
    "gia_ty": "Giá (tỷ)",
    "dien_tich_m2": "Diện tích (m²)",
    "gia_m2_trieu": "Giá/m² (triệu)",
    "quan_clean": "Quận",
})

# Format số
for col in ["Giá (tỷ)", "Diện tích (m²)", "Giá/m² (triệu)"]:
    if col in df_table.columns:
        df_table[col] = df_table[col].round(2)

col_sort, col_asc, col_search = st.columns([2, 1, 3])
with col_sort:
    sort_by = st.selectbox("Sắp xếp theo", ["Giá (tỷ)", "Diện tích (m²)", "Giá/m² (triệu)"])
with col_asc:
    asc = st.selectbox("Thứ tự", ["Giảm dần", "Tăng dần"]) == "Tăng dần"
with col_search:
    search = st.text_input("🔍 Tìm trong tiêu đề", placeholder="Vinhomes, Quận 1...")

if search:
    df_table = df_table[df_table["Tiêu đề"].str.contains(search, case=False, na=False)]

if sort_by in df_table.columns:
    df_table = df_table.sort_values(sort_by, ascending=asc, na_position="last")

st.dataframe(
    df_table.reset_index(drop=True),
    width='stretch',
    height=400,
)

st.caption(f"Hiển thị {len(df_table)} dòng")


# ══════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown(
    "🏠 **BĐS Dashboard** · Dữ liệu từ batdongsan.com.vn · "
    f"Cập nhật lần cuối: {datetime.fromtimestamp(mtime).strftime('%d/%m/%Y %H:%M')}"
)