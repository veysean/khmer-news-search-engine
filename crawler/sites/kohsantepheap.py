"""Koh Santepheap (kohsantepheapdaily.com.kh). Crawled by Gechty.

Site notes:
- The article page shows a province, not the topic. The label comes from the listing page,
  which the core already does (category = listing slug), so don't read the topic from the article.
- Skip /sponsor/ pages (should_skip below).

TODO(Gechty):
1. Read robots.txt and the terms by hand; record both in data_log.md.
2. Fill `listings`: real listing URLs, and `slug` = the listing's slug in the site URL (lowercase).
   A category may be split over several listings as long as the quotas add up.
3. Implement the 5 methods below. Save one listing page and one article page from your browser
   and work out the CSS selectors offline.
4. python -m crawler.run_crawl --site kohsantepheap --by Gechty --test 10
"""

from urllib.parse import urlsplit

from common.constants import QUOTA_PER_CATEGORY, SPORT_QUOTA
from crawler.core.crawl import Listing, ParsedArticle, SiteParser


class KohSantepheapParser(SiteParser):
    name = "kohsantepheap"
    listings = (
        Listing("politics", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("economy", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("entertainment", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("sport", "TODO", quota=SPORT_QUOTA),
        Listing("technology", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("life", "TODO", quota=QUOTA_PER_CATEGORY),
    )

    def should_skip(self, url: str) -> bool:
        return "/sponsor/" in urlsplit(url).path + "/"

    def listing_page_url(self, listing: Listing, page: int) -> str:
        raise NotImplementedError("TODO(Gechty): pagination pattern, e.g. f'{listing.url}/page/{page}'")

    def extract_article_urls(self, html: str, page_url: str) -> list[str]:
        raise NotImplementedError("TODO(Gechty): CSS selector for article links on a listing page")

    def is_article_url(self, url: str) -> bool:
        raise NotImplementedError("TODO(Gechty): regex on the URL path of an article page")

    def article_id(self, url: str) -> str | None:
        raise NotImplementedError("TODO(Gechty): the site's article id from the URL")

    def parse_article(self, html: str, url: str) -> ParsedArticle:
        raise NotImplementedError("TODO(Gechty): title/body/author/date selectors")
