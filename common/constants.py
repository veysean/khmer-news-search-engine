"""Project-wide constants. Keep in sync with schema/article_schema.json (tests check this)."""

# source_site -> doc_id prefix and domain.
SITE_INFO: dict[str, dict[str, str]] = {
    "kampucheathmey": {"prefix": "kt_", "domain": "kampucheathmey.com"},
    "dapnews": {"prefix": "dap_", "domain": "dap-news.com"},
    "cen": {"prefix": "cen_", "domain": "cen.com.kh"},
    "kohsantepheap": {"prefix": "ks_", "domain": "kohsantepheapdaily.com.kh"},
}

SOURCE_SITES: tuple[str, ...] = tuple(SITE_INFO)

MEMBERS: tuple[str, ...] = ("Sonika", "Veysean", "Sivmey", "Gechty")

# Crawl targets per site: 150 per category for 6 category, 200 for sport (CEN has no sport, plus ~150 search-only).
QUOTA_PER_CATEGORY = 150
SPORT_QUOTA = 200
CEN_SEARCH_ONLY_QUOTA = 150

# The 11 fields every crawler must output, in this order.
RAW_FIELDS: tuple[str, ...] = (
    "doc_id",
    "url",
    "source_site",
    "title",
    "body",
    "author",
    "published_date",
    "category",
    "outlinks",
    "crawled_at",
    "crawled_by",
)
