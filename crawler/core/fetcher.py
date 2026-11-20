"""Polite HTTP fetching: robots.txt, >= 2 s between requests per host, descriptive User-Agent,
retries with backoff, and a raw-HTML cache at data/raw/html/<doc_id>.html.
"""

import logging
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import requests

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


class Fetcher:
    def __init__(
        self,
        user_agent: str,
        min_delay: float = 2.0,
        timeout: float = 20.0,
        max_retries: int = 3,
        cache_dir: str | Path | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        if min_delay < 2.0:
            raise ValueError("min_delay must be at least 2 seconds (team crawling rule)")
        self.user_agent = user_agent
        self.min_delay = min_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self._sleep = sleep
        self._clock = clock
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser] = {}
        self.requests_made = 0

    # -- robots.txt ---------------------------------------------------------

    def _robots_for(self, url: str) -> RobotFileParser:
        parts = urlsplit(url)
        root = f"{parts.scheme}://{parts.netloc}"
        if root not in self._robots:
            rp = RobotFileParser(root + "/robots.txt")
            resp = self._request(root + "/robots.txt")
            if resp is None or resp.status_code in (401, 403):
                # Can't read robots.txt or access is denied: be conservative and crawl nothing.
                rp.disallow_all = True
            elif resp.status_code >= 400:
                rp.allow_all = True
            else:
                rp.parse(resp.text.splitlines())
            self._robots[root] = rp
        return self._robots[root]

    def allowed(self, url: str) -> bool:
        return self._robots_for(url).can_fetch(self.user_agent, url)

    def delay_for(self, url: str) -> float:
        rp = self._robots.get("{0.scheme}://{0.netloc}".format(urlsplit(url)))
        crawl_delay = rp.crawl_delay(self.user_agent) if rp else None
        return max(self.min_delay, float(crawl_delay or 0))

    # -- requests -----------------------------------------------------------

    def _wait(self, url: str) -> None:
        host = urlsplit(url).netloc
        last = self._last_request.get(host)
        if last is not None:
            remaining = self.delay_for(url) - (self._clock() - last)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request[host] = self._clock()

    def _request(self, url: str) -> requests.Response | None:
        for attempt in range(self.max_retries + 1):
            self._wait(url)
            self.requests_made += 1
            try:
                resp = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as e:
                log.warning("request failed (%s/%s) %s: %s", attempt + 1, self.max_retries + 1, url, e)
            else:
                if resp.status_code not in RETRY_STATUS:
                    if "charset" not in resp.headers.get("Content-Type", "").lower():
                        resp.encoding = "utf-8"  # requests would guess ISO-8859-1 and garble Khmer
                    return resp
                log.warning("HTTP %s (%s/%s) %s", resp.status_code, attempt + 1, self.max_retries + 1, url)
            if attempt < self.max_retries:
                self._sleep(self.min_delay * 2**attempt)
        return None

    def get(self, url: str) -> str | None:
        """Fetch a page if robots.txt allows it. Returns HTML text, or None on any failure."""
        if not self.allowed(url):
            log.info("blocked by robots.txt: %s", url)
            return None
        resp = self._request(url)
        if resp is None or resp.status_code != 200:
            if resp is not None:
                log.warning("HTTP %s %s", resp.status_code, url)
            return None
        return resp.text

    def get_article(self, url: str, doc_id: str) -> str | None:
        """Like get(), but reads/writes the raw-HTML cache so re-runs never re-download."""
        cache_file = self.cache_dir / f"{doc_id}.html" if self.cache_dir else None
        if cache_file and cache_file.exists():
            return cache_file.read_text(encoding="utf-8")
        html = self.get(url)
        if html is not None and cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(html, encoding="utf-8")
        return html
