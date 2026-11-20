"""Crawl one site.

    # 10-article test crawl -> data/raw/test/test_<site>.jsonl (compare with the team first!)
    python -m crawler.run_crawl --site cen --by Sivmey --test 10

    # full crawl to quota -> data/raw/raw_<site>.jsonl (re-run to resume)
    python -m crawler.run_crawl --site cen --by Sivmey

Raw HTML is cached in data/raw/html/<doc_id>.html, so the full crawl reuses the test pages.
"""

import argparse
import json
import logging
import math
import sys
from pathlib import Path

from common.constants import MEMBERS
from common.paths import CONFIG_DIR, HTML_CACHE_DIR, raw_path, raw_test_path
from crawler.core.crawl import crawl_site
from crawler.core.fetcher import Fetcher
from crawler.sites import SITE_NAMES, get_site


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Crawl one Khmer news site.")
    parser.add_argument("--site", required=True, choices=SITE_NAMES)
    parser.add_argument("--by", required=True, choices=MEMBERS, help="your name (crawled_by)")
    parser.add_argument("--test", type=int, metavar="N", help="test crawl of N articles over all listings")
    parser.add_argument("--only", nargs="+", metavar="SLUG", help="crawl only these listing slugs")
    parser.add_argument("--out", type=Path, help="output JSONL (default depends on --test)")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "crawl_config.json")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if "TODO" in config["user_agent"]:
        parser.error(f"set a real contact in user_agent in {args.config} before crawling")

    site = get_site(args.site)
    site.check_ready()
    fetcher = Fetcher(
        user_agent=config["user_agent"],
        min_delay=config["min_delay_seconds"],
        timeout=config["timeout_seconds"],
        max_retries=config["max_retries"],
        cache_dir=HTML_CACHE_DIR,
    )

    listings = [x for x in site.listings if not args.only or x.slug in args.only]
    if args.test:
        out = args.out or raw_test_path(args.site)
        per_listing = math.ceil(args.test / max(len(listings), 1))
        stats = crawl_site(
            site, fetcher, out, args.by, max_articles=args.test, max_per_listing=per_listing, only=args.only
        )
    else:
        out = args.out or raw_path(args.site)
        stats = crawl_site(site, fetcher, out, args.by, max_pages=config["max_listing_pages"], only=args.only)

    print(f"\n{args.site} -> {out}\n{stats.summary()}  requests={fetcher.requests_made}")
    for example in stats.invalid_examples:
        print(f"  invalid: {example}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
