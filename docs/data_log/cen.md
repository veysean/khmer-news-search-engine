# CEN Data Collection Log

## 1. Source Information

- **Website:** https://www.cen.com.kh/
- **Source site:** `cen`
- **Article URL pattern:** `https://www.cen.com.kh/archives/{article_id}.html`
- **Crawler:** `crawler/sites/cen.py`
- **Collected by:** Sivmey
- **Collection date:** 2026-11-22

## 2. Robots.txt

- **URL:** https://www.cen.com.kh/robots.txt
- **User-agent:** `*`
- **Disallowed path:** `/wp-admin/`
- **Allowed exception:** `/wp-admin/admin-ajax.php`
- **Crawl-delay:** Not specified.

The category and article URLs used by this crawler are outside the disallowed `/wp-admin/` path.

## 3. Terms of Use

- **Status:** Not yet checked.
- The website's Terms of Use have not been verified. This should be reviewed before the full crawl.

## 4. Crawl Rate

- **Minimum request interval:** 2 seconds, following the project requirement.
- No crawl delay was specified in `robots.txt`.

## 5. Categories and Quotas

| Category | Listing URL | Target |
|---|---|---:|
| politics | /category/national/politics | 150 |
| economy | /category/national/business-2 | 150 |
| technology | /category/science-and-technology | 150 |
| entertainment | /category/entertainment | 150 |
| life | /category/heal-beauty | 150 |
| world | /category/world | 75 |
| national | /category/national | 75 |
| **Total** | | **1,050** |

## 6. Crawling Method

- Extract article URLs from category listing pages.
- Follow category pagination to discover more articles.
- Identify articles using the `/archives/{article_id}.html` URL pattern.
- Extract the title, body, author, and publication date.
- Normalize article URLs and avoid duplicate document IDs.
- Use the listing slug as the article category.
- Save records in JSONL format according to the project schema.

## 7. Testing Results

- Test command: `python -m crawler.run_crawl --site cen --by Sivmey --test 70`
- Articles collected: 70
- Schema validation: Passed
- Empty titles: 0
- Empty bodies: 0
- Duplicate document IDs: 0
- All seven categories collected 10 articles each.

## 8. Notes

The full crawl has not yet been performed. The test results are from the 70-article test dataset.
