"""Kampuchea Thmey (kampucheathmey.com). Crawled by Sonika.

Site notes:
- robots.txt sets `Crawl-delay: 10`, which the fetcher honours (about 3 hours for the full crawl).
- Listings live at /category/<slug> and page as /category/<slug>/page/<n>. The short form /<slug>
  serves an old cached page, so don't use it. Each listing page has only 7 articles.
- Article URLs look like /{section}/{numeric id}. The section in an article URL can differ from the
  listing page it was found on. The core always writes the listing slug to `category`, so never read
  the category from the article URL.
- The technology section's slug is `tech`. The team category "life" is split over `health` and
  `belief` (culture/belief).
- KPT+ posts use ordinary article URLs, so they are left out by not crawling the `kpt-plus` listing.
  English (en.kampucheathmey.com) and video pages are skipped in `should_skip` / `is_article_url`.
"""

import re
from urllib.parse import urlsplit

from common.constants import QUOTA_PER_CATEGORY, SPORT_QUOTA
from crawler.core.crawl import Listing, ParsedArticle, SiteParser
from crawler.core.utils import join_paragraphs, make_soup, parse_date, text_or_none

BASE = "https://www.kampucheathmey.com"
HOST = "www.kampucheathmey.com"

# Matches a normalized article path (no trailing slash): /{section}/{numeric id}
ARTICLE_PATH_RE = re.compile(r"^/([a-z0-9-]+)/(\d+)$")
# Sections whose URLs can look like articles but must not be crawled
SKIP_SECTIONS = {"category", "tag", "author", "page", "kpt-plus", "video", "videos"}
# Last paragraph of many articles is a short credit line (matched after removing zero-width spaces), e.g.
# "ដោយ៖ ធឿន វ៉ាន់សុង", "អត្ថបទ៖ វីរបុត្រ", "អត្ថបទដោយ ហ៊ុន សិរីវឌ្ឍន៍", "ដោយ/ ង៉ិល ណារ៉ាត់"
BYLINE_RE = re.compile(r"^(អត្ថបទ\s*ដោយ|អត្ថបទ|ដោយ)(\s*[៖ៈ:/]|\s).{0,50}$")


class KampucheaThmeyParser(SiteParser):
    name = "kampucheathmey"
    listings = (
        Listing("politics", f"{BASE}/category/politics", quota=QUOTA_PER_CATEGORY),
        Listing("business-economic", f"{BASE}/category/business-economic", quota=QUOTA_PER_CATEGORY),
        Listing("entertainment", f"{BASE}/category/entertainment", quota=QUOTA_PER_CATEGORY),
        Listing("sports", f"{BASE}/category/sports", quota=SPORT_QUOTA),
        Listing("tech", f"{BASE}/category/tech", quota=QUOTA_PER_CATEGORY),
        # team category "life" = health + culture/belief, 150 together
        Listing("health", f"{BASE}/category/health", quota=QUOTA_PER_CATEGORY // 2),
        Listing("belief", f"{BASE}/category/belief", quota=QUOTA_PER_CATEGORY // 2),
    )

    def listing_page_url(self, listing: Listing, page: int) -> str:
        return listing.url if page == 1 else f"{listing.url}/page/{page}"

    def extract_article_urls(self, html: str, page_url: str) -> list[str]:
        # Only the main list; the mega menu also links to articles of other sections.
        soup = make_soup(html)
        return [a["href"] for a in soup.select("ul.mvp-blog-story-list li a[href]")]

    def is_article_url(self, url: str) -> bool:
        m = ARTICLE_PATH_RE.match(urlsplit(url).path)
        return m is not None and m[1] not in SKIP_SECTIONS

    def should_skip(self, url: str) -> bool:
        # The base class accepts subdomains; skip the English site (en.) and any other host.
        return urlsplit(url).hostname != HOST

    def article_id(self, url: str) -> str | None:
        m = ARTICLE_PATH_RE.match(urlsplit(url).path)
        return m[2] if m else None

    def parse_article(self, html: str, url: str) -> ParsedArticle:
        soup = make_soup(html)
        title = text_or_none(soup.select_one("h1.mvp-post-title"))

        # Direct <p> children plus <p>s inside Gutenberg group blocks (document order). Ads and Telegram
        # promos are other <div>s and images are <figure>s, so they are left out.
        selector = "#mvp-content-main > p, #mvp-content-main > div.wp-block-group p"
        paragraphs = [p.get_text(" ", strip=True) for p in soup.select(selector)]
        paragraphs = [p for p in paragraphs if p]
        if paragraphs and BYLINE_RE.match(paragraphs[-1].replace("​", "").strip()):
            paragraphs.pop()
        body = join_paragraphs(paragraphs)

        author = text_or_none(soup.select_one("span.author-name"))

        # datetime is local date in Khmer digits, e.g. "២០២៦-១១-០៥"; the meta tag is UTC.
        time_el = soup.select_one("time[itemprop=datePublished]")
        published_date = parse_date(time_el.get("datetime") if time_el else None)
        if published_date is None:
            meta = soup.select_one('meta[property="article:published_time"]')
            published_date = parse_date(meta.get("content") if meta else None)

        return ParsedArticle(title=title, body=body, author=author, published_date=published_date)
