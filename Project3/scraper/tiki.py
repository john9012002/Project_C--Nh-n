"""
Thu thập dữ liệu sản phẩm từ Tiki public API.
Tiki dễ hơn Shopee vì API public, ít bị block hơn.
"""

import time
import random
import logging
import requests
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}

SEARCH_URL = "https://tiki.vn/api/v2/products"


def search_products(keyword: str, limit: int = 40, page: int = 1) -> list[dict]:
    """
    Tìm kiếm sản phẩm trên Tiki.

    Args:
        keyword: Từ khóa tìm kiếm
        limit:   Số sản phẩm mỗi trang
        page:    Số trang (bắt đầu từ 1)
    """
    params = {
        "q": keyword,
        "limit": limit,
        "page": page,
        "sort": "top_seller",
    }
    try:
        resp = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("data") or []
        return [_parse_item(i) for i in items]
    except requests.RequestException as e:
        logger.error(f"Request lỗi cho keyword '{keyword}': {e}")
        return []
    except (KeyError, ValueError) as e:
        logger.error(f"Parse lỗi cho keyword '{keyword}': {e}")
        return []


def _parse_item(item: dict) -> dict:
    """Trích xuất và chuẩn hóa các trường từ raw item Tiki."""
    badges = item.get("badges") or []
    is_official = any(b.get("code") == "official" for b in badges)

    return {
        "item_id":      item.get("id"),
        "shop_id":      item.get("seller_id"),
        "name":         (item.get("name") or "").strip(),
        "price":        (item.get("price") or 0) / 1_000,        # VNĐ → nghìn đồng
        "price_min":    (item.get("price") or 0) / 1_000,
        "price_max":    (item.get("original_price") or item.get("price") or 0) / 1_000,
        "sold":         (item.get("quantity_sold") or {}).get("value") or 0,
        "rating":       round(item.get("rating_average") or 0, 2),
        "rating_count": item.get("review_count") or 0,
        "stock":        0,  # Tiki không trả về stock qua search API
        "shop_name":    (item.get("seller") or {}).get("name") or "",
        "is_official":  int(is_official),
        "brand":        (item.get("brand_name") or "").strip(),
        "image":        item.get("thumbnail_url") or "",
        "scraped_at":   pd.Timestamp.now().isoformat(timespec="seconds"),
        "keyword":      "",
        "source":       "tiki",
    }


def scrape_keywords(
    keywords: list[str],
    pages_per_keyword: int = 1,
    delay_range: tuple[float, float] = (1.5, 3.5),
) -> pd.DataFrame:
    """Scrape nhiều keyword từ Tiki."""
    all_records: list[dict] = []

    for kw in keywords:
        logger.info(f"[Tiki] Scraping keyword: '{kw}'")
        for page in range(1, pages_per_keyword + 1):
            items = search_products(kw, page=page)
            if not items:
                break
            for item in items:
                item["keyword"] = kw
            all_records.extend(items)
            logger.info(f"  Trang {page}: {len(items)} sản phẩm")
            time.sleep(random.uniform(*delay_range))

    if not all_records:
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    df = df.drop_duplicates(subset=["item_id"])
    logger.info(f"[Tiki] Tổng: {len(df)} sản phẩm")
    return df