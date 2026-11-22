# DAP News Data Collection Log

**Crawler:** Veysean  
**Source:** DAP News  
**Website:** https://dap-news.com/  
**Robots.txt:** https://dap-news.com/robots.txt  
**Collection status:** Implementation and testing in progress  
**Target:** 950 articles

## 1. Data Source

DAP News (https://dap-news.com/) is the source of Khmer news articles for this project.

The crawler collects public news articles from six categories:

| Project Category | Website Category URL | Target |
|---|---|---:|
| Politics | `/category/politic/` | 150 |
| Economy | `/category/economic/` | 150 |
| Entertainment | `/category/entertianment/` | 150 |
| Sport | `/category/sport/` | 200 |
| Technology | `/category/technology/` | 150 |
| Life | `/category/health/` | 150 |
| **Total** | | **950** |

The project category names are used in the `category` field of the collected JSONL records.

## 2. Robots.txt and Crawling Policy

**Date checked:** 2026-11-22

The robots.txt file contains the following rules:

```text
User-agent: facebookexternalhit
Allow: /

User-agent: *
Disallow: /wp-admin/
Allow: /
```

### Crawling Decision

- Applicable user-agent group: `User-agent: *`
- Allowed paths: `/`
- Disallowed paths: `/wp-admin/`
- Crawl-delay: Not specified
- The crawler must avoid `/wp-admin/` and its subpaths.
- The project maintains a minimum two-second delay between requests.

### Website Terms

**Review status:** Pending manual review.

Record the relevant website terms, restrictions, and reuse conditions here after reviewing the website's terms or applicable content-use policy.

## 3. Crawler Configuration

| Setting | Value |
|---|---|
| Crawler framework | Python requests and BeautifulSoup |
| User-Agent | `KhmerNewsSearchBot/0.1 (student IR course project)` |
| Minimum request delay | 2 seconds |
| Request timeout | 20 seconds |
| Maximum retries | 3 |
| Maximum listing pages | 300 |
| Parser | `DapNewsParser` |

## 4. Data Extraction

The crawler extracts the following article information:

| Field | Extraction Method |
|---|---|
| Article URL | Category listing article links |
| Article ID | Article URL pattern |
| Title | `h1.post-title.entry-title` |
| Author | `#post-info-wrap .author-name a` |
| Publication date | `time[itemprop="datePublished"]` |
| Body | `#content-area p.wp-block-paragraph` |
| Category | Category listing slug |

If the publication date cannot be extracted from the article page, the date is obtained from the article URL when possible.

The article paragraphs are joined using newline characters.

## 5. Excluded Content

The crawler excludes:

- WordPress administration pages (`/wp-admin/`).
- English-language special sections.
- Advertising and promotional content.
- Special COVID-19 and flood-related sections.
## 6. Collection Results

- Collection date: 2026-11-22
- Output file: `data/raw/raw_dapnews.jsonl`
- Total valid articles: 929
- Target: 950
- Collection completion: 97.79%

### Category Distribution

| Category | Target | Actual Collected |
|---|---:|---:|
| Politics | 150 | 150 |
| Economy | 150 | 150 |
| Entertainment | 150 | 129 |
| Sport | 200 | 200 |
| Technology | 150 | 150 |
| Life | 150 | 150 |
| **Total** | **950** | **929** |

### Publication Date Range

- Earliest publication date: 2019-10-30
- Latest publication date: 2026-11-21

### Missing-Value Statistics

| Field | Null Count |
|---|---:|
| Title | 0 |
| Body | 0 |
| Author | 0 |
| Published date | 0 |

### Entertainment Category Limitation

The entertainment category yielded 129 valid articles.

The next listing page, page 14, returned HTTP 404 and
was manually checked. The page was unavailable, leaving
a shortfall of 21 articles.

### Invalid Article Records

During the initial full crawl, 13 articles were rejected
because their article bodies could not be extracted.

One article (dap_365911) was subsequently recovered
by supporting the legacy `pre.wp-block-code` format.

The remaining 12 records were excluded because their
cached HTML did not contain a usable article body.

### Data Quality

- Total records: 929
- Unique document IDs: 929
- Missing titles: 0
- Missing bodies: 0
- Missing authors: 0
- Missing publication dates: 0