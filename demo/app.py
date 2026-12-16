"""Khmer news search demo: streamlit run demo/app.py (from the repository root)."""

import html
import sys
from pathlib import Path
from urllib.parse import urlencode

# `streamlit run` puts demo/ on sys.path, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from retrieval.search import METHODS, SearchEngine  # noqa: E402

TOKENIZER = "khmernltk"
METHOD_LABELS = {"boolean": "Boolean (AND, OR, NOT)", "tfidf": "TF-IDF", "bm25": "BM25"}
SITE_LABELS = {
    "kampucheathmey": "Kampuchea Thmey",
    "dapnews": "DAP News",
    "cen": "CEN",
    "kohsantepheap": "Koh Santepheap",
}


@st.cache_resource(show_spinner="Loading corpus and index...")
def load_engine() -> SearchEngine:
    engine = SearchEngine()
    engine.index(TOKENIZER)
    return engine


def app_link(params: dict, text: str) -> str:
    """Same-tab link to another view of this app (text must already be HTML-escaped)."""
    return f"<a href='?{html.escape(urlencode(params), quote=True)}' target='_self'>{text}</a>"


def meta_html(doc: dict) -> str:
    """Site, author and date line. An HTML block, so emails in `author` are not turned into links."""
    fields = [
        ("Site", SITE_LABELS.get(doc.get("source_site"), doc.get("source_site"))),
        ("Author", doc.get("author")),
        ("Published", doc.get("published_date")),
    ]
    text = " · ".join(f"{label}: {html.escape(value)}" for label, value in fields if value)
    return f"<div style='color:gray;font-size:0.9em'>{text}</div>"


def render_result(rank: int, doc: dict, search: dict) -> None:
    title = html.escape(doc.get("title") or doc["doc_id"])
    st.markdown(f"**{rank}. {app_link({**search, 'doc': doc['doc_id']}, title)}**", unsafe_allow_html=True)
    st.markdown(meta_html(doc), unsafe_allow_html=True)
    st.divider()


def render_article(doc: dict, search: dict) -> None:
    if search.get("q"):
        st.markdown(app_link(search, "← Back to results"), unsafe_allow_html=True)
    st.header(doc.get("title") or doc["doc_id"], anchor=False)
    st.markdown(meta_html(doc), unsafe_allow_html=True)
    st.divider()
    body = doc.get("body_clean") or doc.get("body") or ""
    paragraphs = [p.strip() for p in body.split("\n") if p.strip()]
    st.markdown("".join(f"<p>{html.escape(p)}</p>" for p in paragraphs), unsafe_allow_html=True)
    if doc.get("url"):
        st.divider()
        url = html.escape(doc["url"], quote=True)
        # HTML block, so markdown does not auto-link the URL text a second time.
        st.markdown(f"<div>Source: <a href='{url}' target='_blank'>{url}</a></div>", unsafe_allow_html=True)


def int_param(name: str, default: int) -> int:
    try:
        return int(st.query_params.get(name, default))
    except ValueError:
        return default


def main() -> None:
    st.set_page_config(page_title="Khmer News Search", page_icon="🔎", layout="centered")

    try:
        engine = load_engine()
    except FileNotFoundError:
        st.error("Index not found. Build it first with `python -m indexing.build_index`.")
        st.stop()

    doc_id = st.query_params.get("doc")
    if doc_id:
        search = {key: st.query_params[key] for key in ("q", "method", "k") if key in st.query_params}
        if doc_id in engine.docs:
            render_article(engine.docs[doc_id], search)
        else:
            st.error(f"Article {doc_id!r} not found.")
            st.markdown(app_link(search, "← Back to search"), unsafe_allow_html=True)
        return

    st.title("Khmer News Search", anchor=False)
    st.caption("Search 4 Cambodian news sites: Kampuchea Thmey, DAP News, CEN and Koh Santepheap.")

    with st.sidebar:
        default = st.query_params.get("method", "bm25")
        method = st.radio(
            "Search method",
            METHODS,
            index=METHODS.index(default) if default in METHODS else METHODS.index("bm25"),
            format_func=lambda m: METHOD_LABELS.get(m, m),
        )
        k = st.slider("Number of results", 5, 50, min(max(int_param("k", 10), 5), 50), step=5)
        if method == "boolean":
            st.info(
                "Use uppercase AND, OR, NOT and parentheses, e.g. "
                "`ស៊ីហ្គេម AND (បាល់ទាត់ OR គុនខ្មែរ)`. Results are newest first."
            )

    query = st.text_input(
        "Search", value=st.query_params.get("q", ""), placeholder="e.g. ការបោះឆ្នោត", label_visibility="collapsed"
    )
    # Keep the URL in sync so the browser's Back button returns to this search.
    search = {"q": query, "method": method, "k": str(k)}
    st.query_params.from_dict(search if query.strip() else {"method": method, "k": str(k)})
    if not query.strip():
        st.write(f"{len(engine.docs):,} articles indexed. Type a Khmer query to search.")
        return

    try:
        results = engine.search(query, method=method, tokenizer=TOKENIZER, k=k)
    except ValueError as e:
        st.error(f"Invalid query: {e}")
        return

    if not results:
        st.warning("No results found.")
        return

    st.caption(f"{len(results)} results · {METHOD_LABELS.get(method, method)}")
    for rank, doc in enumerate(results, start=1):
        render_result(rank, doc, search)


main()
