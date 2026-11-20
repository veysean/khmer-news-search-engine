"""CEN (cen.com.kh). Crawled by Sivmey.

Site notes:
- No sport section: 150 per category for the other 5 categories.
- Plus ~150 International/National articles that are only reachable through search;
  their category is the search listing's slug.

TODO(Sivmey):
1. Read robots.txt and the terms by hand; record both in data_log.md.
   Check that the search pages are allowed by robots.txt.
2. Fill `listings`: real listing URLs, and `slug` = the listing's slug in the site URL (lowercase).
   For the search-only listings, url = the search results URL.
   A category may be split over several listings as long as the quotas add up.
3. Implement the 5 methods below. Save one listing page and one article page from your browser
   and work out the CSS selectors offline.
4. python -m crawler.run_crawl --site cen --by Sivmey --test 10
"""

from common.constants import CEN_SEARCH_ONLY_QUOTA, QUOTA_PER_CATEGORY
from crawler.core.crawl import Listing, ParsedArticle, SiteParser


class CenParser(SiteParser):
    name = "cen"
    listings = (
        Listing("politics", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("economy", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("entertainment", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("technology", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("life", "TODO", quota=QUOTA_PER_CATEGORY),
        # Search-only, outside the 6 categories.
        Listing("international", "TODO", quota=CEN_SEARCH_ONLY_QUOTA // 2),
        Listing("national", "TODO", quota=CEN_SEARCH_ONLY_QUOTA // 2),
    )

    def listing_page_url(self, listing: Listing, page: int) -> str:
        raise NotImplementedError("TODO(Sivmey): pagination pattern (category and search pages)")

    def extract_article_urls(self, html: str, page_url: str) -> list[str]:
        raise NotImplementedError("TODO(Sivmey): CSS selector for article links on a listing page")

    def is_article_url(self, url: str) -> bool:
        raise NotImplementedError("TODO(Sivmey): regex on the URL path of an article page")

    def article_id(self, url: str) -> str | None:
        raise NotImplementedError("TODO(Sivmey): the site's article id from the URL")

    def parse_article(self, html: str, url: str) -> ParsedArticle:
        raise NotImplementedError("TODO(Sivmey): title/body/author/date selectors")
