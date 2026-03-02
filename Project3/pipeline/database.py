"""
Quản lý lưu trữ dữ liệu vào SQLite.
Schema giữ nguyên lịch sử để theo dõi biến động giá theo thời gian.
"""

import sqlite3
import logging
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "data" / "price_intel.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    item_id       TEXT,
    shop_id       TEXT,
    name          TEXT,
    price         REAL,
    price_min     REAL,
    price_max     REAL,
    sold          INTEGER,
    rating        REAL,
    rating_count  INTEGER,
    stock         INTEGER,
    shop_name     TEXT,
    is_official   INTEGER DEFAULT 0,
    brand         TEXT,
    image         TEXT,
    keyword       TEXT,
    source        TEXT DEFAULT 'shopee',
    scraped_at    TEXT,
    PRIMARY KEY (item_id, source, scraped_at)
);

CREATE INDEX IF NOT EXISTS idx_scraped_at  ON products(scraped_at);
CREATE INDEX IF NOT EXISTS idx_keyword     ON products(keyword);
CREATE INDEX IF NOT EXISTS idx_item_source ON products(item_id, source);
"""


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Khởi tạo database và tạo bảng nếu chưa có."""
    with get_connection() as conn:
        conn.executescript(SCHEMA)
    logger.info(f"Database ready: {DB_PATH}")


def save(df: pd.DataFrame, source: str = "shopee") -> int:
    """
    Lưu DataFrame vào DB. Bỏ qua các record đã tồn tại.

    Returns:
        Số record thực sự được chèn.
    """
    if df.empty:
        logger.warning("DataFrame rỗng, không có gì để lưu.")
        return 0

    df = df.copy()
    if "source" not in df.columns:
        df["source"] = source

    required = [
        "item_id", "shop_id", "name", "price", "price_min", "price_max",
        "sold", "rating", "rating_count", "stock", "shop_name",
        "is_official", "brand", "image", "keyword", "source", "scraped_at"
    ]
    for col in required:
        if col not in df.columns:
            df[col] = None

    df = df[required].drop_duplicates(subset=["item_id", "source", "scraped_at"])

    with get_connection() as conn:
        before = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        df.to_sql("products", conn, if_exists="append", index=False, method="multi")
        after = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]

    inserted = after - before
    logger.info(f"Đã lưu {inserted} record mới (bỏ qua {len(df) - inserted} duplicate)")
    return inserted


def load_latest(keyword: str = None, source: str = None) -> pd.DataFrame:
    """Load snapshot mới nhất của tất cả sản phẩm."""
    where = ["scraped_at = (SELECT MAX(scraped_at) FROM products)"]
    params: list = []

    if keyword:
        where.append("keyword = ?")
        params.append(keyword)
    if source:
        where.append("source = ?")
        params.append(source)

    query = f"SELECT * FROM products WHERE {' AND '.join(where)}"
    with get_connection() as conn:
        return pd.read_sql(query, conn, params=params)


def load_price_history(item_id: str, source: str = "shopee") -> pd.DataFrame:
    """Load toàn bộ lịch sử giá của 1 sản phẩm."""
    query = """
        SELECT scraped_at, price, price_min, price_max, sold, stock, rating
        FROM products
        WHERE item_id = ? AND source = ?
        ORDER BY scraped_at
    """
    with get_connection() as conn:
        df = pd.read_sql(query, conn, params=(str(item_id), source))
    df["scraped_at"] = pd.to_datetime(df["scraped_at"])
    return df


def load_all(keyword: str = None, source: str = None) -> pd.DataFrame:
    """Load toàn bộ lịch sử (tất cả các ngày)."""
    where = ["1=1"]
    params: list = []

    if keyword:
        where.append("keyword = ?")
        params.append(keyword)
    if source:
        where.append("source = ?")
        params.append(source)

    query = f"SELECT * FROM products WHERE {' AND '.join(where)} ORDER BY scraped_at"
    with get_connection() as conn:
        df = pd.read_sql(query, conn, params=params)
    df["scraped_at"] = pd.to_datetime(df["scraped_at"])
    return df


def get_keywords() -> list[str]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT DISTINCT keyword FROM products ORDER BY keyword"
        ).fetchall()
    return [r[0] for r in rows if r[0]]


def get_sources() -> list[str]:
    with get_connection() as conn:
        rows = conn.execute("SELECT DISTINCT source FROM products").fetchall()
    return [r[0] for r in rows]


def get_snapshot_dates() -> list[str]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT DISTINCT DATE(scraped_at) as d FROM products ORDER BY d DESC"
        ).fetchall()
    return [r[0] for r in rows]