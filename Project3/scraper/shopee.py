"""
Thu thập dữ liệu sản phẩm từ Shopee API nội bộ.
"""

import time
import random
import logging
import requests
import pandas as pd
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://shopee.vn/",
    "Accept": "application/json",
}

SEARCH_URL = "https://shopee.vn/api/v4/search/search_items"


def search_products(keyword: str, limit: int = 50, newest: int = 0) -> list[dict]:
    """
    Tìm kiếm sản phẩm trên Shopee theo keyword.

    Args:
        keyword: Từ khóa tìm kiếm (ví dụ: "iphone 15")
        limit:   Số sản phẩm tối đa mỗi trang (max 50)
        newest:  Offset phân trang (0, 50, 100, ...)

    Returns:
        Danh sách dict đã được parse sẵn.
    """
    params = {
        "by": "relevancy",
        "keyword": keyword,
        "limit": limit,
        "newest": newest,
        "order": "desc",
        "page_type": "search",
        "scenario": "PAGE_GLOBAL_SEARCH",
        "version": 2,
    }
    try:
        resp = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("items") or []
        return [_parse_item(i["item_basic"]) for i in items if "item_basic" in i]
    except requests.RequestException as e:
        logger.error(f"Request lỗi cho keyword '{keyword}': {e}")
        return []
    except (KeyError, ValueError) as e:
        logger.error(f"Parse lỗi cho keyword '{keyword}': {e}")
        return []


def _parse_item(item: dict) -> dict:
    """Trích xuất và chuẩn hóa các trường từ raw item Shopee."""
    rating_info = item.get("item_rating") or {}
    rating_counts = rating_info.get("rating_count") or [0, 0, 0, 0, 0, 0]

    return {
        "item_id":      item.get("itemid"),
        "shop_id":      item.get("shopid"),
        "name":         (item.get("name") or "").strip(),
        "price":        (item.get("price") or 0) / 100_000,
        "price_min":    (item.get("price_min") or 0) / 100_000,
        "price_max":    (item.get("price_max") or 0) / 100_000,
        "sold":         item.get("historical_sold") or 0,
        "rating":       round(rating_info.get("rating_star") or 0, 2),
        "rating_count": rating_counts[0] if rating_counts else 0,
        "stock":        item.get("stock") or 0,
        "shop_name":    (item.get("shop_name") or "").strip(),
        "is_official":  int(bool(item.get("is_official_shop"))),
        "brand":        (item.get("brand") or "").strip(),
        "image":        item.get("image") or "",
        "scraped_at":   pd.Timestamp.now().isoformat(timespec="seconds"),
        "keyword":      "",  # Gán sau trong scrape_keywords()
    }


def scrape_keywords(
    keywords: list[str],
    pages_per_keyword: int = 1,
    delay_range: tuple[float, float] = (2.0, 5.0),
) -> pd.DataFrame:
    """
    Scrape nhiều keyword, hỗ trợ phân trang và delay ngẫu nhiên.

    Args:
        keywords:           Danh sách keyword cần scrape
        pages_per_keyword:  Số trang mỗi keyword (mỗi trang 50 sản phẩm)
        delay_range:        (min, max) giây delay giữa các request

    Returns:
        DataFrame tổng hợp tất cả kết quả.
    """
    all_records: list[dict] = []

    for kw in keywords:
        logger.info(f"Scraping keyword: '{kw}'")
        for page in range(pages_per_keyword):
            newest = page * 50
            items = search_products(kw, limit=50, newest=newest)
            if not items:
                logger.warning(f"  Không có kết quả trang {page + 1} cho '{kw}'")
                break

            for item in items:
                item["keyword"] = kw
            all_records.extend(items)
            logger.info(f"  Trang {page + 1}: {len(items)} sản phẩm")

            time.sleep(random.uniform(*delay_range))

    if not all_records:
        logger.warning("Không có dữ liệu nào được thu thập.")
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    df = df.drop_duplicates(subset=["item_id"])
    logger.info(f"Tổng cộng: {len(df)} sản phẩm (sau dedup)")
    return df