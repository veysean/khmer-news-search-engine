"""Kampuchea Thmey (kampucheathmey.com). Crawled by Sonika.

Site notes:
- The section in an article URL can differ from the listing page it was found on. The core always
  writes the listing slug to `category`, so never read the category from the article URL.

TODO(Sonika):
1. Read robots.txt and the terms by hand; record both in data_log.md.
2. Fill `listings`: real listing URLs, and `slug` = the listing's slug in the site URL (lowercase).
   A category may be split over several listings (e.g. "life" = health 50 + society 50 + culture 50)
   as long as the quotas add up.
3. Implement the 5 methods below. Save one listing page and one article page from your browser
   and work out the CSS selectors offline.
4. python -m crawler.run_crawl --site kampucheathmey --by Sonika --test 10
"""

from common.constants import QUOTA_PER_CATEGORY, SPORT_QUOTA
from crawler.core.crawl import Listing, ParsedArticle, SiteParser


class KampucheaThmeyParser(SiteParser):
    name = "kampucheathmey"
    listings = (
        Listing("politics", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("economy", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("entertainment", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("sport", "TODO", quota=SPORT_QUOTA),
        Listing("technology", "TODO", quota=QUOTA_PER_CATEGORY),
        Listing("life", "TODO", quota=QUOTA_PER_CATEGORY),
    )

    def listing_page_url(self, listing: Listing, page: int) -> str:
        raise NotImplementedError("TODO(Sonika): pagination pattern, e.g. f'{listing.url}/page/{page}'")

    def extract_article_urls(self, html: str, page_url: str) -> list[str]:
        raise NotImplementedError("TODO(Sonika): CSS selector for article links on a listing page")

    def is_article_url(self, url: str) -> bool:
        raise NotImplementedError("TODO(Sonika): regex on the URL path of an article page")

    def article_id(self, url: str) -> str | None:
        raise NotImplementedError("TODO(Sonika): the site's article id from the URL")

    def parse_article(self, html: str, url: str) -> ParsedArticle:
        raise NotImplementedError("TODO(Sonika): title/body/author/date selectors")
