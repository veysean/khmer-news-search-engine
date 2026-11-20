"""Site parsers. Each module defines one SiteParser subclass; register it here."""

from importlib import import_module

from crawler.core.crawl import SiteParser

# source_site -> "module:ClassName"
_REGISTRY = {
    "kampucheathmey": "crawler.sites.kampucheathmey:KampucheaThmeyParser",
    "dapnews": "crawler.sites.dapnews:DapNewsParser",
    "cen": "crawler.sites.cen:CenParser",
    "kohsantepheap": "crawler.sites.kohsantepheap:KohSantepheapParser",
}

SITE_NAMES = tuple(_REGISTRY)


def get_site(name: str) -> SiteParser:
    module_name, class_name = _REGISTRY[name].split(":")
    return getattr(import_module(module_name), class_name)()
