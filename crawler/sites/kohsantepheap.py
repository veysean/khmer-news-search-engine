"""Koh Santepheap (kohsantepheapdaily.com.kh). Crawled by Gechty.

Site notes (checked 2026-11-22, details in docs/data_log/kohsantepheap.md):
- The HTML category page shows a fixed, hand-picked set of ~22 posts: /page/N and ?paged=N return
  the same posts, and "load more" is a POST to admin-ajax.php (GET ignores `paged`). The REST API
  ignores its category filter. The category RSS feed does page with GET (?paged=N), so listings
  use the feed. It gives 1 post per page, so the crawl makes ~2 requests per article.
- The article page shows a province, not the topic. The core sets category = listing slug,
  so never read the topic from the article.
- life-social is a mixed section (every post on the site is tagged with it), so the "life"
  category uses the health listing instead (team decision, see the data log).
- Skip /sponsor/ pages and the mixed important-news section.
"""

import re
from urllib.parse import urlsplit

from common.constants import QUOTA_PER_CATEGORY, SPORT_QUOTA
from crawler.core.crawl import Listing, ParsedArticle, SiteParser
from crawler.core.utils import join_paragraphs, make_soup, parse_date, text_or_none

BASE = "https://kohsantepheapdaily.com.kh"

# Normalized article path: /article/{id}.html
ARTICLE_PATH_RE = re.compile(r"^/article/(\d+)\.html$")
# One <item> of the RSS feed, and its <link>
FEED_ITEM_RE = re.compile(r"<item\b.*?</item>", re.DOTALL)
FEED_LINK_RE = re.compile(r"<link>\s*([^<\s]+)\s*</link>")


def _feed(slug: str) -> str:
    return f"{BASE}/category/{slug}/feed"


class KohSantepheapParser(SiteParser):
    name = "kohsantepheap"
    listings = (
        Listing("politic", _feed("politic"), quota=QUOTA_PER_CATEGORY),
        Listing("money", _feed("money"), quota=QUOTA_PER_CATEGORY),
        Listing("sport", _feed("sport"), quota=SPORT_QUOTA),
        Listing("technology", _feed("technology"), quota=QUOTA_PER_CATEGORY),
        Listing("entetaintment", _feed("entetaintment"), quota=QUOTA_PER_CATEGORY),
        Listing("health", _feed("health"), quota=QUOTA_PER_CATEGORY),
    )

    def should_skip(self, url: str) -> bool:
        path = urlsplit(url).path + "/"
        return "/sponsor/" in path or "/important-news/" in path

    def listing_page_url(self, listing: Listing, page: int) -> str:
        return listing.url if page == 1 else f"{listing.url}?paged={page}"

    def extract_article_urls(self, html: str, page_url: str) -> list[str]:
        # The listing is an RSS feed; the HTML parser would drop the text of <link>, so use regex.
        urls: list[str] = []
        for item in FEED_ITEM_RE.findall(html):
            m = FEED_LINK_RE.search(item)
            if m and m[1] not in urls:
                urls.append(m[1])
        return urls

    def is_article_url(self, url: str) -> bool:
        return ARTICLE_PATH_RE.match(urlsplit(url).path) is not None

    def article_id(self, url: str) -> str | None:
        m = ARTICLE_PATH_RE.match(urlsplit(url).path)
        return m[1] if m else None

    def parse_article(self, html: str, url: str) -> ParsedArticle:
        soup = make_soup(html)
        # The first <h1> on the page is the site logo; the headline is in the article highlight.
        title = text_or_none(soup.select_one("section#article_highlight h1"))
        if title is None:
            og = soup.select_one('meta[property="og:title"]')
            title = (og.get("content") or "").strip() or None if og else None

        # Body: direct <p> children only (ad blocks are divs, images are figures, author box is a div).
        content = soup.select_one("section.main-article-box div.content-text")
        body = join_paragraphs(content.find_all("p", recursive=False)) if content else None

        # Author: the reporter (first name in the creator box); the second name is the editor.
        author = text_or_none(soup.select_one("div.creator-box h4 a"))

        date_el = soup.select_one("div.left-recap time.entry-date") or soup.select_one("time.entry-date")
        published = parse_date(text_or_none(date_el))
        if published is None and date_el is not None:
            published = parse_date(date_el.get("datetime"))
        if published is None:
            meta = soup.select_one('meta[property="article:published_time"]')
            published = parse_date(meta.get("content")) if meta else None

        return ParsedArticle(title=title, body=body, author=author, published_date=published)
