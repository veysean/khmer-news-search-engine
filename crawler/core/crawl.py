"""Shared crawl loop. A site only supplies a small SiteParser (seeds, pagination, selectors).

Flow per listing (category) page:
    listing page -> article URLs -> fetch (cached) -> site.parse_article -> 11-field record
    -> schema check -> append to JSONL
The category of a record is ALWAYS the listing slug it was found under, never the URL section.
If an article appears under two listings, the first one crawled wins (doc_id is unique per file).
Re-running resumes: doc_ids already in the output file are skipped and count toward quotas.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from common.constants import RAW_FIELDS, SITE_INFO
from common.jsonl import append_jsonl, read_jsonl
from crawler.core.utils import make_soup, normalize_url, now_iso
from schema.validate import validate_record

if TYPE_CHECKING:
    from crawler.core.fetcher import Fetcher

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Listing:
    """One seed listing (category) page of a site."""

    slug: str  # written to record["category"]; lowercase a-z0-9_-
    url: str  # first page of the listing
    quota: int  # articles to collect from this listing


@dataclass
class ParsedArticle:
    """What a site parser extracts from one article page. Use None (never "") for missing values."""

    title: str | None
    body: str | None
    author: str | None = None
    published_date: str | None = None  # YYYY-MM-DD; crawler.core.utils.parse_date helps


class SiteParser(ABC):
    """Base class for crawler/sites/<site>.py. Subclasses set `name` and `listings`
    and implement the abstract methods; everything else is shared."""

    name: str  # source_site value, a key of common.constants.SITE_INFO
    listings: tuple[Listing, ...]
    keep_query: bool = False  # set True if article URLs need their ?query to be unique

    @property
    def prefix(self) -> str:
        return SITE_INFO[self.name]["prefix"]

    @property
    def domain(self) -> str:
        return SITE_INFO[self.name]["domain"]

    def check_ready(self) -> None:
        """Raise if the parser still has TODO placeholders."""
        todo = [listing.slug for listing in self.listings if "TODO" in listing.url]
        if todo:
            raise RuntimeError(f"{self.name}: fill in the listing URLs for {todo} in crawler/sites/")

    def normalize(self, url: str, base: str | None = None) -> str | None:
        return normalize_url(url, base=base, keep_query=self.keep_query)

    def is_same_site(self, url: str) -> bool:
        host = (urlsplit(url).hostname or "").lower()
        return host == self.domain or host.endswith("." + self.domain)

    def should_skip(self, url: str) -> bool:
        """Override to skip URLs that look like articles but aren't (e.g. sponsored pages)."""
        return False

    def extract_outlinks(self, html: str, page_url: str) -> list[str]:
        """Same-site article URLs linked from the page (normalized, unique, without the page itself).

        Default: every <a href> on the page. Override if you want only links inside the article body.
        """
        own = self.normalize(page_url)
        out: list[str] = []
        for a in make_soup(html).find_all("a", href=True):
            url = self.normalize(a["href"], base=page_url)
            if (
                url
                and url != own
                and url not in out
                and self.is_same_site(url)
                and self.is_article_url(url)
                and not self.should_skip(url)
            ):
                out.append(url)
        return out

    # -- implement these in each site ---------------------------------------

    @abstractmethod
    def listing_page_url(self, listing: Listing, page: int) -> str:
        """URL of page `page` (1-based) of a listing. Page 1 is usually listing.url."""

    @abstractmethod
    def extract_article_urls(self, html: str, page_url: str) -> list[str]:
        """Article links on a listing page, in page order (may be relative; core normalizes)."""

    @abstractmethod
    def is_article_url(self, url: str) -> bool:
        """True if a normalized same-site URL is an article page (not a category/tag/author page)."""

    @abstractmethod
    def article_id(self, url: str) -> str | None:
        """The site's own article id from the URL (without prefix), e.g. '123456'."""

    @abstractmethod
    def parse_article(self, html: str, url: str) -> ParsedArticle:
        """Extract title, body (paragraphs joined by \\n), author and published date."""


def build_record(
    site: SiteParser,
    *,
    url: str,
    doc_id: str,
    parsed: ParsedArticle,
    category: str,
    outlinks: list[str],
    crawled_by: str,
) -> dict:
    """Assemble the 11-field record in schema order. Empty strings become None."""
    record = {
        "doc_id": doc_id,
        "url": url,
        "source_site": site.name,
        "title": parsed.title or None,
        "body": parsed.body or None,
        "author": parsed.author or None,
        "published_date": parsed.published_date or None,
        "category": category,
        "outlinks": outlinks,
        "crawled_at": now_iso(),
        "crawled_by": crawled_by,
    }
    assert tuple(record) == RAW_FIELDS
    return record


@dataclass
class CrawlStats:
    saved: Counter = field(default_factory=Counter)  # per category, including resumed records
    new: int = 0
    failed_fetch: int = 0
    invalid: int = 0
    invalid_examples: list[str] = field(default_factory=list)

    def summary(self) -> str:
        per_cat = ", ".join(f"{k}={v}" for k, v in sorted(self.saved.items()))
        return (
            f"new={self.new} failed_fetch={self.failed_fetch} invalid={self.invalid} "
            f"total={sum(self.saved.values())} [{per_cat}]"
        )


def crawl_site(
    site: SiteParser,
    fetcher: Fetcher,
    out_path: str | Path,
    crawled_by: str,
    *,
    max_articles: int | None = None,
    max_per_listing: int | None = None,
    max_pages: int = 300,
    only: list[str] | None = None,
) -> CrawlStats:
    """Crawl every listing of `site` up to its quota and append valid records to `out_path`.

    max_articles / max_per_listing cap this run (used for the 10-article test crawl);
    only restricts to some listing slugs.
    """
    out_path = Path(out_path)
    stats = CrawlStats()
    seen: set[str] = set()
    if out_path.exists():
        for record in read_jsonl(out_path):
            seen.add(record["doc_id"])
            stats.saved[record["category"]] += 1
        log.info("resuming: %d records already in %s", len(seen), out_path)

    def run_full() -> bool:
        return max_articles is not None and stats.new >= max_articles

    for listing in site.listings:
        if only and listing.slug not in only:
            continue
        target = listing.quota if max_per_listing is None else min(listing.quota, max_per_listing)
        for page in range(1, max_pages + 1):
            if stats.saved[listing.slug] >= target or run_full():
                break
            page_url = site.listing_page_url(listing, page)
            html = fetcher.get(page_url)
            if html is None:
                break
            urls = site.extract_article_urls(html, page_url)
            if not urls:
                log.info("%s: no articles on page %d, stopping", listing.slug, page)
                break
            for raw_url in urls:
                if stats.saved[listing.slug] >= target or run_full():
                    break
                url = site.normalize(raw_url, base=page_url)
                if not url or not site.is_article_url(url) or site.should_skip(url):
                    continue
                article_id = site.article_id(url)
                if not article_id:
                    continue
                doc_id = site.prefix + article_id
                if doc_id in seen:
                    continue
                seen.add(doc_id)

                article_html = fetcher.get_article(url, doc_id)
                if article_html is None:
                    stats.failed_fetch += 1
                    continue
                record = build_record(
                    site,
                    url=url,
                    doc_id=doc_id,
                    parsed=site.parse_article(article_html, url),
                    category=listing.slug,
                    outlinks=site.extract_outlinks(article_html, url),
                    crawled_by=crawled_by,
                )
                errors = validate_record(record)
                if errors:
                    stats.invalid += 1
                    if len(stats.invalid_examples) < 20:
                        stats.invalid_examples.append(f"{url}: {'; '.join(errors)}")
                    log.warning("invalid record %s: %s", url, errors)
                    continue
                append_jsonl(out_path, record)
                stats.saved[listing.slug] += 1
                stats.new += 1
                log.info("[%s %d/%d] %s", listing.slug, stats.saved[listing.slug], target, doc_id)
    return stats
