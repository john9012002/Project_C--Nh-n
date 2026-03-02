"""
Entry point chạy toàn bộ pipeline thu thập dữ liệu.

Cách dùng:
    python run.py                     # Chạy tất cả keyword mặc định
    python run.py --keyword "iphone"  # Chỉ 1 keyword
    python run.py --source tiki       # Chỉ Tiki
    python run.py --pages 2           # 2 trang/keyword = 100 sản phẩm
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from scraper.shopee    import scrape_keywords as shopee_scrape
from scraper.tiki      import scrape_keywords as tiki_scrape
from pipeline.database import init_db, save
from pipeline.cleaner  import clean

Path("data").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data/scraper.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ── Chỉnh keyword tùy ngành hàng bạn muốn phân tích ──
DEFAULT_KEYWORDS = [
    "điện thoại samsung",
    "iphone cũ",
    "xiaomi 5g",
    "tai nghe bluetooth",
    "laptop gaming",
]


def run(keywords: list[str], sources: list[str], pages: int = 1) -> None:
    logger.info(f"=== Bắt đầu | keywords={len(keywords)} | sources={sources} | pages={pages} ===")
    init_db()

    if "shopee" in sources:
        logger.info("--- Shopee ---")
        df = shopee_scrape(keywords, pages_per_keyword=pages)
        if not df.empty:
            df["source"] = "shopee"
            save(clean(df), source="shopee")

    if "tiki" in sources:
        logger.info("--- Tiki ---")
        df = tiki_scrape(keywords, pages_per_keyword=pages)
        if not df.empty:
            df["source"] = "tiki"
            save(clean(df), source="tiki")

    logger.info("=== Hoàn thành ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyword", type=str)
    parser.add_argument("--source",  default="all", choices=["shopee", "tiki", "all"])
    parser.add_argument("--pages",   type=int, default=1)
    args = parser.parse_args()

    kws  = [args.keyword] if args.keyword else DEFAULT_KEYWORDS
    srcs = ["shopee", "tiki"] if args.source == "all" else [args.source]

    run(keywords=kws, sources=srcs, pages=args.pages)