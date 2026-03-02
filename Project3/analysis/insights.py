"""
Các hàm phân tích chuyên sâu.
Mỗi hàm trả về DataFrame có thể plot trực tiếp bằng Plotly.
"""

import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def segment_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Phân tích số listing, doanh số, rating theo phân khúc giá.
    Tính Supply-Demand Gap: listing nhiều nhưng sales ít = oversupplied.
    """
    if "price_segment" not in df.columns:
        return pd.DataFrame()

    result = (
        df.groupby("price_segment", observed=True)
        .agg(
            so_listing     = ("item_id", "count"),
            gia_tb         = ("price",   "mean"),
            tong_ban       = ("sold",    "sum"),
            rating_tb      = ("rating",  "mean"),
            ban_tb_listing = ("sold",    "mean"),
        )
        .round(2)
    )
    result["listing_pct"] = (result["so_listing"] / result["so_listing"].sum() * 100).round(1)
    result["sales_pct"]   = (result["tong_ban"]   / result["tong_ban"].sum()   * 100).round(1)
    result["sd_gap"]      = (result["listing_pct"] - result["sales_pct"]).round(1)
    return result.reset_index()


def detect_fake_sales(df: pd.DataFrame, threshold_pct: float = 30.0) -> pd.DataFrame:
    """
    Phát hiện sản phẩm có khả năng bị nâng giá rồi giảm (fake discount).
    Logic: price_max cao hơn price_min >= threshold_pct.
    """
    df = df.copy()
    if "price_spread_pct" not in df.columns:
        df["price_spread_pct"] = np.where(
            df["price_min"] > 0,
            (df["price_max"] - df["price_min"]) / df["price_min"] * 100,
            0
        )

    suspicious = df[df["price_spread_pct"] >= threshold_pct].copy()
    suspicious = suspicious.sort_values("price_spread_pct", ascending=False)
    return suspicious[[
        "name", "shop_name", "price_min", "price_max",
        "price_spread_pct", "sold", "rating", "source"
    ]].head(30)


def price_sweet_spot(df: pd.DataFrame, bins: int = 15) -> pd.DataFrame:
    """Tìm khoảng giá có tổng doanh số cao nhất."""
    df = df[df["price"] > 0].copy()
    df["price_bin"] = pd.cut(df["price"], bins=bins)

    result = (
        df.groupby("price_bin", observed=True)
        .agg(
            tong_ban    = ("sold",    "sum"),
            so_san_pham = ("item_id", "count"),
            gia_tb      = ("price",   "mean"),
        )
        .reset_index()
    )
    result["price_label"] = result["price_bin"].apply(
        lambda x: f"{x.left/1000:.0f}k–{x.right/1000:.0f}k" if pd.notna(x) else "N/A"
    )
    return result.sort_values("tong_ban", ascending=False)


def official_vs_normal(df: pd.DataFrame) -> pd.DataFrame:
    """So sánh giá, rating, doanh số giữa Official Shop và shop thường."""
    df = df.copy()
    df["shop_type"] = df["is_official"].map({1: "Official Shop", 0: "Shop thường"})

    return (
        df.groupby("shop_type")
        .agg(
            so_listing     = ("item_id", "count"),
            gia_tb         = ("price",   "mean"),
            rating_tb      = ("rating",  "mean"),
            tong_ban       = ("sold",    "sum"),
            ban_trung_binh = ("sold",    "mean"),
        )
        .round(2)
        .reset_index()
    )


def value_ranking(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """
    Xếp hạng sản phẩm theo composite score.
    Score = 40% rating + 35% doanh số + 25% giá thấp.
    """
    df = df[df["rating"] > 0].copy()

    def _norm(s: pd.Series) -> pd.Series:
        mn, mx = s.min(), s.max()
        return (s - mn) / (mx - mn) if mx > mn else pd.Series(0.5, index=s.index)

    df["r_rating"] = _norm(df["rating"])
    df["r_sold"]   = _norm(df["sold"])
    df["r_price"]  = 1 - _norm(df["price"])  # Giá thấp = điểm cao

    df["value_score"] = (
        df["r_rating"] * 0.40 +
        df["r_sold"]   * 0.35 +
        df["r_price"]  * 0.25
    ).round(4)

    cols = ["name", "shop_name", "price", "rating", "sold",
            "value_score", "is_official", "source", "keyword"]
    cols = [c for c in cols if c in df.columns]
    return df.nlargest(top_n, "value_score")[cols].reset_index(drop=True)


def price_trend(history_df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính biến động giá theo thời gian cho 1 sản phẩm.
    Input: DataFrame từ pipeline.load_price_history()
    """
    if history_df.empty:
        return history_df

    df = history_df.sort_values("scraped_at").copy()
    df["price_change"]     = df["price"].diff()
    df["price_change_pct"] = df["price"].pct_change() * 100
    df["price_7d_avg"]     = df["price"].rolling(7, min_periods=1).mean()
    return df.round(2)


def brand_market_share(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Phân tích thị phần theo brand dựa trên số listing và tổng doanh số."""
    df = df[df["brand"].str.strip() != ""].copy()
    if df.empty:
        return pd.DataFrame()

    result = (
        df.groupby("brand")
        .agg(
            so_listing = ("item_id", "count"),
            tong_ban   = ("sold",    "sum"),
            gia_tb     = ("price",   "mean"),
            rating_tb  = ("rating",  "mean"),
        )
        .round(2)
    )
    result["listing_share"] = (result["so_listing"] / result["so_listing"].sum() * 100).round(1)
    result["sales_share"]   = (result["tong_ban"]   / result["tong_ban"].sum()   * 100).round(1)
    return result.nlargest(top_n, "tong_ban").reset_index()


def quick_stats(df: pd.DataFrame) -> dict:
    """Trả về dict các số liệu nhanh để hiển thị metric cards trên dashboard."""
    if df.empty:
        return {}
    return {
        "tong_san_pham":  len(df),
        "gia_tb":         round(df["price"].mean(), 1),
        "gia_trung_vi":   round(df["price"].median(), 1),
        "tong_luot_ban":  int(df["sold"].sum()),
        "rating_tb":      round(df["rating"].mean(), 2),
        "so_shop":        df["shop_id"].nunique(),
        "pct_official":   round(df["is_official"].mean() * 100, 1),
        "so_keyword":     df["keyword"].nunique(),
    }