"""
Làm sạch và chuẩn hóa dữ liệu thô từ scraper trước khi lưu vào DB.
"""

import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pipeline làm sạch tổng thể.
    Thứ tự: validate → normalize → filter outliers → enrich
    """
    if df.empty:
        return df

    n_before = len(df)
    df = df.copy()
    df = _validate_required(df)
    df = _normalize_types(df)
    df = _clean_text(df)
    df = _filter_outliers(df)
    df = _enrich(df)

    logger.info(f"Cleaner: {n_before} → {len(df)} records ({n_before - len(df)} dropped)")
    return df


def _validate_required(df: pd.DataFrame) -> pd.DataFrame:
    """Loại bỏ record thiếu trường bắt buộc."""
    before = len(df)
    df = df.dropna(subset=["item_id", "name", "price"])
    df = df[df["name"].str.strip() != ""]
    df = df[df["price"] > 0]
    if len(df) < before:
        logger.debug(f"Dropped {before - len(df)} records thiếu trường bắt buộc")
    return df


def _normalize_types(df: pd.DataFrame) -> pd.DataFrame:
    """Ép kiểu dữ liệu đúng."""
    numeric_cols = ["price", "price_min", "price_max", "sold", "rating", "rating_count", "stock"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if "is_official" in df.columns:
        df["is_official"] = df["is_official"].fillna(0).astype(int)

    df["item_id"] = df["item_id"].astype(str)
    return df


def _clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa text fields."""
    for col in ["name", "shop_name", "brand", "keyword"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .fillna("")
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
            )
    return df


def _filter_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Loại bỏ các record có giá trị bất thường."""
    before = len(df)
    # Giá hợp lý: 10k - 500 triệu VNĐ (đơn vị nghìn đồng)
    df = df[(df["price"] >= 10) & (df["price"] <= 500_000)]
    if "rating" in df.columns:
        df = df[(df["rating"] >= 0) & (df["rating"] <= 5)]
    if len(df) < before:
        logger.debug(f"Dropped {before - len(df)} outlier records")
    return df


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm các cột tính toán hữu ích."""
    # Chênh lệch giá min/max theo %
    df["price_spread_pct"] = np.where(
        df["price_min"] > 0,
        (df["price_max"] - df["price_min"]) / df["price_min"] * 100,
        0,
    ).round(2)

    # Phân khúc giá
    bins   = [0, 500, 2_000, 5_000, 10_000, 20_000, float("inf")]
    labels = ["Dưới 500k", "500k-2tr", "2-5tr", "5-10tr", "10-20tr", "Trên 20tr"]
    df["price_segment"] = pd.cut(df["price"], bins=bins, labels=labels)

    # Flag bán chạy: top 20% doanh số
    q80 = df["sold"].quantile(0.8)
    df["is_bestseller"] = (df["sold"] >= q80).astype(int)

    return df