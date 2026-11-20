"""DAP News (dap-news.com). Crawled by Veysean.

Site notes:
- Article URLs look like /{section}/{YYYY}/{MM}/{DD}/{id}/ so the date is also in the URL.
  `is_article_url`, `article_id` and `date_from_url` below already follow that pattern;
  check them against real URLs and adjust if needed.
- Use date_from_url() as a fallback when the page's own date is missing or unparsable.

TODO(Veysean):
1. Read robots.txt and the terms by hand; record both in data_log.md.
2. Fill `listings`: real listing URLs, and `slug` = the listing's slug in the site URL (lowercase).
   A category may be split over several listings as long as the quotas add up.
3. Implement the 3 remaining methods. Save one listing page and one article page from your browser
   and work out the CSS selectors offline.
4. python -m crawler.run_crawl --site dapnews --by Veysean --test 10
"""

import re
from urllib.parse import urlsplit

from common.constants import QUOTA_PER_CATEGORY, SPORT_QUOTA
from crawler.core.crawl import Listing, ParsedArticle, SiteParser

# Matches a normalized path (no trailing slash): /{section}/{YYYY}/{MM}/{DD}/{id}
ARTICLE_PATH_RE = re.compile(r"^/([^/]+)/(\d{4})/(\d{2})/(\d{2})/([A-Za-z0-9-]+)$")


class DapNewsParser(SiteParser):
    name = "dapnews"
    listings = (
        Listing("politics", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("economy", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("entertainment", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("sport", "TODO", quota=SPORT_QUOTA),
        Listing("technology", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("life", "TODO", quota=QUOTA_PER_CATEGORY),
    )

    def listing_page_url(self, listing: Listing, page: int) -> str:
        raise NotImplementedError("TODO(Veysean): pagination pattern, e.g. f'{listing.url}/page/{page}'")

    def extract_article_urls(self, html: str, page_url: str) -> list[str]:
        raise NotImplementedError("TODO(Veysean): CSS selector for article links on a listing page")

    def is_article_url(self, url: str) -> bool:
        return ARTICLE_PATH_RE.match(urlsplit(url).path) is not None

    def article_id(self, url: str) -> str | None:
        m = ARTICLE_PATH_RE.match(urlsplit(url).path)
        return m[5] if m else None

    @staticmethod
    def date_from_url(url: str) -> str | None:
        m = ARTICLE_PATH_RE.match(urlsplit(url).path)
        return f"{m[2]}-{m[3]}-{m[4]}" if m else None

    def parse_article(self, html: str, url: str) -> ParsedArticle:
        raise NotImplementedError("TODO(Veysean): title/body/author/date selectors")
