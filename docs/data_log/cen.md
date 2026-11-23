# CEN Data Collection Log

## 1. Source Information

- **Website:** https://cen.com.kh/ (Cambodia Express News, PEN MEDIA GROUP Co.,LTD)
- **Source site:** `cen`
- **Article URL pattern:** `https://cen.com.kh/archives/{article_id}.html`
- **Crawler:** `crawler/sites/cen.py`
- **Collected by:** Sivmey
- **Collection date:** 2026-11-22
- **Status:** Complete, 900 / 900 articles

## 2. Robots.txt

- **URL:** https://cen.com.kh/robots.txt
- **Date checked:** 2026-11-22 (re-checked 2026-11-23)
- **User-agent:** `*`
- **Disallowed path:** `/wp-admin/`
- **Allowed exception:** `/wp-admin/admin-ajax.php`
- **Crawl-delay:** Not specified.

The category and article URLs used by this crawler are outside the disallowed `/wp-admin/` path.

## 3. Terms of Use

- **Date checked:** 2026-11-23
- The site has no terms of use, privacy policy or about page. `/terms`, `/terms-of-use`,
  `/terms-and-conditions`, `/privacy-policy`, `/about` and `/about-us` all return 404, and the footer
  links to no policy page. The only contact is info@cen.com.kh.
- The footer shows "Copyright © 2023 Cambodia Express News by PEN MEDIA GROUP Co.,LTD" and the notice
  "ហាមយកអត្ថបទពី CEN ទៅផ្សាយបន្តដោយគ្មានការអនុញ្ញាត" (taking CEN articles to republish without
  permission is prohibited). Most article bodies also end with a copyright line, e.g.
  "រក្សាសិទ្ធិគ្រប់យ៉ាងដោយ CEN" (all rights reserved by CEN).
- No rule against crawling was found. We do not republish articles: the text is used only to build a
  search index for a non-commercial student course project in a private repository, and the search
  application shows the headline, a short snippet and a link to the original article.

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
| **Total** | | **900** |

`world` and `national` are search-only listings outside the six team categories. CEN has no sport section.

## 6. Crawling Method

- Extract article URLs from category listing pages.
- Follow category pagination to discover more articles.
- Identify articles using the `/archives/{article_id}.html` URL pattern.
- Extract the title, body, author, and publication date.
- Normalize article URLs and avoid duplicate document IDs.
- Use the listing slug as the article category.
- Save records in JSONL format according to the project schema.

## 7. Collection Results

- Command: `python -m crawler.run_crawl --site cen --by Sivmey`
- Records written: 2026-11-22 18:01 to 18:33 (+07:00)
- Output file: `data/raw/raw_cen.jsonl`
- Schema validation (`python -m schema.validate data/raw/raw_cen.jsonl`): OK

### Category Distribution

| Category | Target | Collected |
|---|---:|---:|
| politics | 150 | 150 |
| economy | 150 | 150 |
| technology | 150 | 150 |
| entertainment | 150 | 150 |
| life | 150 | 150 |
| world | 75 | 75 |
| national | 75 | 75 |
| **Total** | **900** | **900** |

No category is short of its quota.

### Publication Date Range

- Earliest: 2022-05-07
- Latest: 2026-11-22
- Per year: 2022: 106, 2023: 117, 2024: 98, 2025: 131, 2026: 448

### Missing Values and Duplicates

- Nulls: 0 in every field (title, body, author, published_date included).
- Duplicate `doc_id`, `url`, `title` or `body`: 0. The `national` listing also contains politics and
  economy articles, but no article was saved twice.
- Bodies shorter than 200 characters: 3 (`cen_929801`, `cen_928298`, `cen_553603`).
- Authors: Pen Srey Neat 832, Leng Khun 60, CEN 5, Nency Cen 2, ly cen 1.

## 8. Manual Check (5 random records)

Checked on 2026-11-23 against the live article pages: title, date, author and body all match.

| doc_id | category | published_date | author | result |
|---|---|---|---|---|
| `cen_812757` | entertainment | 2025-01-28 | Pen Srey Neat | match |
| `cen_876456` | entertainment | 2025-11-29 | Pen Srey Neat | match |
| `cen_921514` | economy | 2026-09-15 | Pen Srey Neat | match |
| `cen_928670` | economy | 2026-11-02 | Pen Srey Neat | match |
| `cen_810712` | entertainment | 2025-01-20 | Leng Khun | match |

## 9. Problems and Known Issues

- **Two URL hosts:** the `world` and `national` listings were crawled from `www.cen.com.kh`, so those
  150 records and their outlinks use `www.cen.com.kh`, while the other 750 use `cen.com.kh`. Both hosts
  serve the same articles. To be normalized to `cen.com.kh` in preprocessing.
- **Outlinks:** 897 of 900 records have the same 3 outlinks, which come from a "latest posts" box shown
  on every page. They are not useful for link analysis.
- **Author:** "Pen Srey Neat" is the posting account on 832 records. The actual writer is sometimes named
  only in the copyright line at the end of the body (e.g. "រក្សាសិទ្ធដោយ៖សុទ្ធលី").
- **Copyright line in the body:** most bodies end with "រក្សាសិទ្ធិ…ដោយ…" attached to the last sentence
  (not on its own line). To be removed in preprocessing.
- **Out-of-order article id:** `cen_843021` is dated 2026-11-17 although nearby ids are from May 2025.
  Checked on the live page: the article (49th ASEAN Summit) is really from 2026-11-17, so the date is
  correct.
- **Short body:** `cen_553603` (78 characters) only introduces an audio clip; it will be dropped by the
  200-character rule in preprocessing.
