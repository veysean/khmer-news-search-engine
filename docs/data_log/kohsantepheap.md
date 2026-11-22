# Data log: Koh Santepheap (`kohsantepheap`)

- **Crawled by:** Gechty
- **Site:** https://kohsantepheapdaily.com.kh
- **Output:** `data/raw/raw_kohsantepheap.jsonl` (doc_id prefix `ks_`)

## 1. robots.txt and terms

**Date checked:** 2026-11-22

robots.txt (https://kohsantepheapdaily.com.kh/robots.txt, HTTP 200), full content:

```
User-agent: *
Disallow: /wp-admin/
Allow: /wp-admin/admin-ajax.php
```

- **Disallowed paths:** `/wp-admin/` only (with `/wp-admin/admin-ajax.php` allowed). This applies to all user agents.
- **Crawl-delay:** none set, so the crawler uses the team minimum of 2 s between requests (`config/crawl_config.json`).
- **Sitemap:** none listed in robots.txt.
- The paths we crawl are allowed. Checked with Python's `urllib.robotparser`, the parser the shared fetcher uses: `/category/<slug>`, its later pages and `/article/<id>.html`.

**Terms:** the site links to no terms of use, privacy policy or about page. `/terms`, `/terms-of-use`, `/terms-and-conditions`, `/privacy-policy`, `/about` and `/about-us` all return 404. The only info page is `/contact-us` (email info@kspg.co, phone +855 23 987 118, Koh Santepheap Media, Phnom Penh). The footer has no copyright notice or scraping rule. We found no rule against crawling. The data is used only for a non-commercial student course project. We request politely: robots.txt respected, ≥ 2 s delay, a descriptive User-Agent, and every article fetched once and cached.

## 2. Listings crawled

| team category | listing slug (= `category`) | listing URL | quota | collected |
|---|---|---|---|---|
| politics | politic | https://kohsantepheapdaily.com.kh/category/politic/feed | 150 | 150 |
| economy | money | https://kohsantepheapdaily.com.kh/category/money/feed | 150 | 150 |
| sport | sport | https://kohsantepheapdaily.com.kh/category/sport/feed | 200 | 200 |
| technology | technology | https://kohsantepheapdaily.com.kh/category/technology/feed | 150 | 150 |
| entertainment | entetaintment | https://kohsantepheapdaily.com.kh/category/entetaintment/feed | 150 | 150 |
| life | health | https://kohsantepheapdaily.com.kh/category/health/feed | 150 | 150 |
| | | | **950** | **950** |

Skipped: `/sponsor/` pages, and the mixed `/category/important-news` section.

### Why the RSS feed (pagination)

Checked 2026-11-22:

- **HTML category page** `/category/<slug>`: shows a fixed, hand-picked set of about 22 posts, not the newest ones. `/category/<slug>/page/N` and `?paged=N` return the same 22 posts.
- **"Load more" button**: a POST to `/wp-admin/admin-ajax.php` (`action=kspg_ajax_category_load_more`). Over GET it ignores `paged` and returns the same posts every time. The shared fetcher only sends GET.
- **WordPress REST API** `/wp-json/wp/v2/posts?categories=N`: ignores the category filter. It returned the same total (320,180, every post on the site) for every category.
- **Category RSS feed** `/category/<slug>/feed?paged=N`: GET, filtered by category, newest first. It works, but returns **1 post per page**, so the crawl makes about 2 requests per article. The feeds are deep enough for the quotas (politic page 50 is Jul 2025, health page 160 is Jun 2026).

### Why `health` instead of `life-social` (team category "life")

`life-social` is a mixed section: every post on the site carries the life-social tag alongside its real section (national news, health, traffic…). Its feed is effectively "all news". The site also ignores category exclusions such as `?cat=571,-5`, so it cannot be narrowed. Decision (Gechty, 2026-11-22): use the `health` listing, which includes its child `healthiness`, for the team's "life" category. Records carry `category = "health"`.

### Article page selectors

- **title:** `section#article_highlight h1`, falling back to `og:title`. The first `<h1>` on the page is the logo.
- **body:** direct `<p>` children of `section.main-article-box div.content-text`. Ad blocks (`div.kohsa-*`), images and the author box are not `<p>`, so they are left out.
- **author:** the first `div.creator-box h4 a`, the reporter. The second name is the editor (`កែសម្រួលដោយ`). Some reporters are credited as `សហការី` ("collaborator"); this is kept as written.
- **published_date:** `div.left-recap time.entry-date`, e.g. `០៦ ខែ វិច្ឆិកា ឆ្នាំ ២០២៦ ម៉ោង ១៤:១៧`, read by `parse_date`.
- **outlinks:** the default (all same-site article links on the page). Mostly the 8 "related posts" links.

## 3. Crawl runs

- 2026-11-22: test crawl of 10 articles, 2 each from politic, money, sport, technology and entetaintment, plus a separate test of 2 health articles. 0 invalid, 0 failed fetches, and `schema.validate` OK.
- 2026-11-22: full crawl, one category per run with `--only`, in the listing order. `crawled_at` runs from 2026-11-22T08:57+07:00 to 10:35+07:00.

## 4. Results

- **Total records:** 950. All doc_ids and URLs are unique; `source_site = kohsantepheap` and `crawled_by = Gechty` on every record.
- `python -m schema.validate data/raw/raw_kohsantepheap.jsonl`: **OK** (0 errors).
- **Nulls per field:**

  | field | nulls |
  |---|---|
  | title | 0 |
  | body | 0 |
  | author | 55 (money 30, health 11, technology 9, politic 2, entetaintment 2, sport 1) |
  | published_date | 0 |

  `outlinks` is never empty.
- **Body length:** 272 to 7,597 characters, median 1,968. No body is under 200 characters.
- **Date range (`published_date`):** 2022-04-29 to 2026-11-21.

  | category | oldest | newest |
  |---|---|---|
  | politic | 2024-02-06 | 2026-11-06 |
  | money | 2022-04-29 | 2025-05-12 |
  | sport | 2026-07-02 | 2026-11-20 |
  | technology | 2022-12-07 | 2026-09-04 |
  | entetaintment | 2026-09-18 | 2026-11-20 |
  | health | 2026-06-29 | 2026-11-21 |

## 5. Manual check (5 random records)

Checked title, body, date and category of the saved records:

| doc_id | category | date | title |
|---|---|---|---|
| ks_2306665 | sport | 2026-10-27 | ASEAN university sport event preparation |
| ks_2019939 | money | 2024-12-16 | opening bank accounts for children |
| ks_2279020 | sport | 2026-08-19 | South African boxer Ncedo Gomba dies |
| ks_2314565 | entetaintment | 2026-11-17 | zodiac luck article |
| ks_2100093 | politic | 2025-07-09 | Hun Sen statement on Thai politicians |

Titles, bodies (article paragraphs only, no ads or menus), dates and categories are correct. Also checked the 20 bodies that contain words like Facebook, Telegram or ចុច ("click"): they are real article text (stories about those apps), not share buttons.

## 6. Problems and shortfalls

- **No shortfall:** every category reached its quota.
- **Category:** the label above the headline on article pages is a province, not the topic. `category` comes from the listing slug only.
- **life-social → health:** "life" uses the `health` listing (see section 2).
- **Pagination:** the HTML listing pages don't page, so the feed is used. It gives 1 post per page, which means about 2 requests per article.
- **Older articles:** `money` and `technology` have few recent posts, so their articles reach back to 2022.
- **Null authors (55):** these pages have no author box. Mostly older posts, so `author` is null. The `<meta name="author">` tag (the WordPress account that posted) is deliberately not used.
- **Generic author credits:** `សហការី` ("collaborator", 209 records) is a generic credit, kept as written.
- **Outlinks:** these are the article page's "related / latest posts" links, which show the newest posts at crawl time, not links chosen for each article. There are only 53 distinct outlink sets across 950 records; the most common one is shared by 191 records. Keep this in mind when using outlinks for the link graph or PageRank.
- **Raw text:** about 121 titles start with a zero-width space (U+200B). Text is stored raw, not cleaned, and preprocessing handles it.
