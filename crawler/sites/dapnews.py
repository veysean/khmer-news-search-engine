"""DAP News (dap-news.com). Crawled by Veysean.

Site notes:
- Article URLs look like /{section}/{YYYY}/{MM}/{DD}/{id}/.
- Use date_from_url() as a fallback when the page's own date
  is missing or unparsable.
- robots.txt checked on 2026-11-22:
  /wp-admin/ is disallowed; other public paths are allowed.
- Maintain the project's minimum 2-second request delay.

TODO(Veysean):
1. Review and record the website's terms.
2. Inspect a category listing page and implement
   extract_article_urls().
3. Run the 10-article test crawl.
"""

import re
from urllib.parse import urlsplit

from common.constants import QUOTA_PER_CATEGORY, SPORT_QUOTA
from crawler.core.crawl import Listing, ParsedArticle, SiteParser
from crawler.core.utils import (
    join_paragraphs,
    make_soup,
    parse_date,
    text_or_none,
)

# Matches a normalized article path:
# /{section}/{YYYY}/{MM}/{DD}/{id}
ARTICLE_PATH_RE = re.compile(r"^/([^/]+)/(\d{4})/(\d{2})/(\d{2})/([A-Za-z0-9-]+)$")


class DapNewsParser(SiteParser):
    name = "dapnews"

    listings = (
        Listing(
            "politics",
            "https://dap-news.com/category/politic/",
            quota=QUOTA_PER_CATEGORY,
        ),
        Listing(
            "economy",
            "https://dap-news.com/category/economic/",
            quota=QUOTA_PER_CATEGORY,
        ),
        Listing(
            "entertainment",
            "https://dap-news.com/category/entertianment/",
            quota=QUOTA_PER_CATEGORY,
        ),
        Listing(
            "sport",
            "https://dap-news.com/category/sport/",
            quota=SPORT_QUOTA,
        ),
        Listing(
            "technology",
            "https://dap-news.com/category/technology/",
            quota=QUOTA_PER_CATEGORY,
        ),
        Listing(
            "life",
            "https://dap-news.com/category/health/",
            quota=QUOTA_PER_CATEGORY,
        ),
    )

    def listing_page_url(self, listing: Listing, page: int) -> str:
        """Return the URL of a category listing page."""

        if page < 1:
            raise ValueError("Page number must be at least 1")

        if page == 1:
            return listing.url

        return f"{listing.url.rstrip('/')}/page/{page}/"

    def extract_article_urls(self, html: str, page_url: str) -> list[str]:
        """Extract article URLs from a category listing page."""

        soup = make_soup(html)

        urls = []
        seen = set()

        # Select article links inside the listing cards
        article_links = soup.select('#archive-list-wrap ul.archive-list li.infinite-post > a[rel~="bookmark"]')

        for link in article_links:
            href = link.get("href")

            if not href:
                continue

            # Convert relative URLs into normalized absolute URLs
            url = self.normalize(href, base=page_url)

            if not url:
                continue

            # Only accept DAP News article URLs
            if not self.is_same_site(url):
                continue

            if not self.is_article_url(url):
                continue

            # Exclude special sections outside the project scope
            if self.should_skip(url):
                continue

            # Avoid duplicate article URLs
            if url not in seen:
                seen.add(url)
                urls.append(url)

        return urls

    def should_skip(self, url: str) -> bool:
        """Skip special sections that are outside the project scope."""

        path_parts = {part.lower() for part in urlsplit(url).path.split("/") if part}

        skipped_sections = {
            "advertising",
            "en",
            "covid",
            "covid-19",
            "flood",
        }

        return bool(path_parts & skipped_sections)

    def is_article_url(self, url: str) -> bool:
        """Check whether a URL matches the DAP News article pattern."""

        return ARTICLE_PATH_RE.match(urlsplit(url).path) is not None

    def article_id(self, url: str) -> str | None:
        """Extract the article ID from its URL."""

        match = ARTICLE_PATH_RE.match(urlsplit(url).path)

        return match[5] if match else None

    @staticmethod
    def date_from_url(url: str) -> str | None:
        """Extract the publication date from the article URL."""

        match = ARTICLE_PATH_RE.match(urlsplit(url).path)

        if not match:
            return None

        return f"{match[2]}-{match[3]}-{match[4]}"

    def parse_article(self, html: str, url: str) -> ParsedArticle:
        """Extract title, body, author and publication date."""

        soup = make_soup(html)

        # 1. Extract article title
        title_element = soup.select_one("h1.post-title.entry-title")
        title = text_or_none(title_element)

        # 2. Extract author from article header
        author_element = soup.select_one("#post-info-wrap .author-name a")
        author = text_or_none(author_element)

        # 3. Extract publication date
        date_element = soup.select_one('#post-info-wrap time[itemprop="datePublished"]')

        date_value = date_element.get("datetime") if date_element else None

        published_date = parse_date(date_value or text_or_none(date_element)) or self.date_from_url(url)

        # 4. Extract article body
        body_container = soup.select_one("#content-area")
        paragraphs = []

        if body_container:
            # Format 1: WordPress paragraph blocks
            paragraphs = body_container.select("p.wp-block-paragraph")

            # Format 2: Older articles with unclassed paragraphs
            if not paragraphs:
                content_main = body_container.select_one("#content-main")

                if content_main:
                    paragraphs = content_main.find_all(
                        "p",
                        recursive=False,
                    )

        body_paragraphs = []

        for paragraph in paragraphs:
            # Ignore embedded videos
            if paragraph.find(["iframe", "video"]):
                continue

            paragraph_text = text_or_none(paragraph)

            if not paragraph_text:
                continue

            # Detect author byline, e.g. ដោយ៖លី ភីលីព
            if re.match(r"^ដោយ\s*[:：៖]", paragraph_text):
                byline_author = re.sub(
                    r"^ដោយ\s*[:：៖]\s*",
                    "",
                    paragraph_text,
                ).strip()

                if byline_author and (author is None or author.strip().casefold() in {"dap news", "dapnews"}):
                    author = byline_author

                continue

            body_paragraphs.append(paragraph)

        body = join_paragraphs(body_paragraphs)

        # 5. Fallback for older articles using WordPress code blocks
        if body is None and body_container:
            legacy_text_block = body_container.select_one("#content-main pre.wp-block-code")

            legacy_text = text_or_none(legacy_text_block)

            # Only accept substantial text, not short code or empty blocks.
            if legacy_text and len(legacy_text) >= 100:
                body = legacy_text

        return ParsedArticle(
            title=title,
            body=body,
            author=author,
            published_date=published_date,
        )
