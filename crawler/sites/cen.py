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

import re
from urllib.parse import urlsplit

from common.constants import CEN_SEARCH_ONLY_QUOTA, QUOTA_PER_CATEGORY
from crawler.core.crawl import Listing, ParsedArticle, SiteParser
from crawler.core.utils import (
    join_paragraphs,
    make_soup,
    parse_date,
    text_or_none,
)

# Match CEN article URLs and capture the article ID.
ARTICLE_PATTERN = re.compile(r"^/archives/(\d+)\.html$")


class CenParser(SiteParser):
    name = "cen"
    listings = (
        Listing(
            "politics",
            "https://cen.com.kh/category/national/politics",
            quota=QUOTA_PER_CATEGORY,
        ),
        Listing("economy", "https://cen.com.kh/category/national/business-2", quota=QUOTA_PER_CATEGORY),
        Listing(
            "entertainment",
            "https://cen.com.kh/category/entertainment",
            quota=QUOTA_PER_CATEGORY,
        ),
        Listing(
            "technology",
            "https://cen.com.kh/category/science-and-technology",
            quota=QUOTA_PER_CATEGORY,
        ),
        Listing(
            "life",
            "https://cen.com.kh/category/heal-beauty",
            quota=QUOTA_PER_CATEGORY,
        ),
        # Search-only, outside the 6 categories.
        Listing("world", "https://www.cen.com.kh/category/world", quota=CEN_SEARCH_ONLY_QUOTA // 2),
        Listing(
            "national",
            "https://www.cen.com.kh/category/national",
            quota=CEN_SEARCH_ONLY_QUOTA // 2,
        ),
    )

    def listing_page_url(self, listing: Listing, page: int) -> str:
        if page < 1:
            raise ValueError("Page number must be at least 1")

        if page == 1:
            return listing.url

        return f"{listing.url.rstrip('/')}/page/{page}/"

    def extract_article_urls(self, html: str, page_url: str) -> list[str]:
        soup = make_soup(html)

        selectors = [
            "#tdi_49 .td-module-title a",
            "#tdi_54 .td-module-title a",
        ]

        article_urls = []
        seen = set()

        for selector in selectors:
            for anchor in soup.select(selector):
                href = anchor.get("href")

                if not href:
                    continue

                url = self.normalize(href, base=page_url)

                if not url:
                    continue

                if not self.is_same_site(url):
                    continue

                if not self.is_article_url(url):
                    continue

                if self.should_skip(url):
                    continue

                if url not in seen:
                    seen.add(url)
                    article_urls.append(url)

        return article_urls

    def is_article_url(self, url: str) -> bool:
        path = urlsplit(url).path
        return ARTICLE_PATTERN.fullmatch(path) is not None

    def article_id(self, url: str) -> str | None:
        path = urlsplit(url).path
        match = ARTICLE_PATTERN.fullmatch(path)

        return match.group(1) if match else None

    def parse_article(self, html: str, url: str) -> ParsedArticle:
        soup = make_soup(html)

        # Extract title
        title_element = soup.select_one(".tdb-title-text") or soup.select_one("h1")
        title = text_or_none(title_element)

        # Extract author
        author_element = soup.select_one(".tdb-author-name") or soup.select_one(".td-post-author-name")
        author = text_or_none(author_element)

        # Extract publication date
        date_element = soup.select_one("time")
        published_date = None

        if date_element:
            date_text = date_element.get("datetime") or date_element.get_text(" ", strip=True)
            published_date = parse_date(date_text)

        # Extract article body
        content = soup.select_one(".td-post-content .tdb-block-inner")

        if content:
            paragraphs = content.find_all("p")
            if paragraphs:
                body = join_paragraphs(paragraphs)
            else:
                body = text_or_none(content)
        else:
            body = None

        return ParsedArticle(
            title=title,
            body=body,
            author=author,
            published_date=published_date,
        )
