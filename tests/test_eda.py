"""Tests for preprocessing/eda.py, on small artificial datasets (never the real raw corpus).

Invisible characters are written as escapes (\\u200b ...) so the tests can be read.
"""

import json
from pathlib import Path

import pytest

from common.constants import RAW_FIELDS, SITE_INFO, SOURCE_SITES
from common.jsonl import write_jsonl
from preprocessing import eda
from schema.validate import validate_record

ZWSP, NBSP, LRM = "\u200b", "\u00a0", "\u200e"


def make_record(site: str = "cen", article_id: str = "1", **overrides) -> dict:
    """A record that passes schema.validate; override any field."""
    info = SITE_INFO[site]
    record = {
        "doc_id": f"{info['prefix']}{article_id}",
        "url": f"https://{info['domain']}/article/{article_id}",
        "source_site": site,
        "title": f"ព័ត៌មាន {article_id}",
        "body": f"អត្ថបទ {article_id}\nកថាខណ្ឌទីពីរ",
        "author": "Author",
        "published_date": "2026-01-15",
        "category": "politics",
        "outlinks": [],
        "crawled_at": "2026-11-20T14:03:00+07:00",
        "crawled_by": "Veysean",
    }
    record.update(overrides)
    return record


def write_site(tmp_path: Path, site: str, records: list[dict]) -> Path:
    path = tmp_path / f"raw_{site}.jsonl"
    write_jsonl(path, records)
    return path


# ---------------------------------------------------------------------------------------------------------------
# Loading and combining
# ---------------------------------------------------------------------------------------------------------------


def test_make_record_is_schema_valid():
    for site in SOURCE_SITES:
        assert validate_record(make_record(site)) == []


def test_iter_raw_records_combines_files_in_order_and_preserves_records(tmp_path):
    khmer_title = f"ចំណងជើង{ZWSP}ខ្មែរ ២០២៦"
    cen = [make_record("cen", "1"), make_record("cen", "2")]
    dap = [make_record("dapnews", "9", title=khmer_title)]
    paths = [write_site(tmp_path, "cen", cen), write_site(tmp_path, "dapnews", dap)]

    records = list(eda.iter_raw_records(paths))

    assert records == cen + dap  # concatenated, unchanged, in file order
    assert all(tuple(r) == RAW_FIELDS for r in records)  # all 11 fields (category included), original order
    assert records[2]["title"] == khmer_title  # Khmer, Khmer digits and ZWSP preserved


def test_file_stats_and_describe_files(tmp_path):
    good = write_site(tmp_path, "cen", [make_record("cen", "1"), make_record("cen", "2")])
    mixed = write_site(tmp_path, "dapnews", [make_record("dapnews", "1"), make_record("cen", "3")])
    file_stats: dict = {}

    records = list(eda.iter_raw_records([good, mixed], file_stats))

    assert file_stats[str(good)] == {"records": 2, "source_mismatch": 0}
    assert file_stats[str(mixed)] == {"records": 2, "source_mismatch": 1}
    files = eda.describe_files([good, mixed], file_stats)
    assert [(f["name"], f["records"]) for f in files] == [("raw_cen.jsonl", 2), ("raw_dapnews.jsonl", 2)]
    assert files[0]["bytes"] == good.stat().st_size
    assert eda.overview_stats(records)["by_source"]["cen"]["count"] == 3  # counted by source_site, not by file


def test_default_raw_paths_cover_every_site():
    assert [p.name for p in eda.default_raw_paths()] == [f"raw_{s}.jsonl" for s in SOURCE_SITES]


def test_missing_file_is_reported_before_reading(tmp_path):
    present = write_site(tmp_path, "cen", [make_record()])
    with pytest.raises(eda.RawDataError, match=r"not found.*raw_dapnews\.jsonl"):
        eda.iter_raw_records([present, tmp_path / "raw_dapnews.jsonl"])


def test_malformed_json_names_the_file(tmp_path):
    path = tmp_path / "raw_cen.jsonl"
    path.write_text(json.dumps(make_record()) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(eda.RawDataError, match=r"raw_cen\.jsonl: invalid JSON after 1 valid record"):
        list(eda.iter_raw_records([path]))


def test_non_object_line_is_an_error(tmp_path):
    path = tmp_path / "raw_cen.jsonl"
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(eda.RawDataError, match="not a JSON object"):
        list(eda.iter_raw_records([path]))


def test_reading_and_analyzing_does_not_modify_files(tmp_path):
    path = write_site(tmp_path, "cen", [make_record("cen", "1"), make_record("cen", "1")])
    before = path.read_bytes()
    eda.analyze_raw_data(eda.iter_raw_records([path]))
    assert path.read_bytes() == before


# ---------------------------------------------------------------------------------------------------------------
# Overview, missing values, validation
# ---------------------------------------------------------------------------------------------------------------


def test_overview_counts_sources_and_unexpected_values():
    records = [make_record("cen", "1"), make_record("cen", "2"), make_record("dapnews", "1")]
    records += [make_record("cen", "3", source_site="other"), make_record("cen", "4", source_site=None)]

    ov = eda.overview_stats(records)

    assert ov["total"] == 5
    assert ov["by_source"]["cen"] == {"count": 2, "pct": 40.0}
    assert list(ov["by_source"])[:2] == ["dapnews", "cen"]  # SOURCE_SITES order first
    assert ov["unexpected_or_missing_source"] == 2
    assert ov["unexpected_values"] == {eda.MISSING_SOURCE: 1, "other": 1}


def test_missing_values_distinguish_null_empty_whitespace_and_empty_lists():
    records = [
        make_record("cen", "1", author=None),
        make_record("cen", "2", author=""),
        make_record("cen", "3", author="   "),
        make_record("cen", "4", outlinks=["https://cen.com.kh/article/1"]),
    ]
    del records[1]["published_date"]

    fields = eda.missing_value_stats(records)["overall"]

    author = fields["author"]
    assert (author["null"], author["empty_string"], author["whitespace_only"]) == (1, 1, 1)
    assert (author["missing"], author["missing_pct"]) == (3, 75.0)
    assert fields["published_date"]["absent_key"] == 1
    assert fields["outlinks"]["empty_list"] == 3
    assert fields["outlinks"]["missing"] == 0  # an empty outlinks list is not missing data
    assert list(fields) == list(RAW_FIELDS)


def test_missing_authors_per_source():
    records = [make_record("cen", "1", author=None), make_record("kohsantepheap", "2", author=None)]
    records.append(make_record("kohsantepheap", "3", author="សហការី"))  # placeholder is a value, not missing
    by_source = eda.missing_value_stats(records)["by_source"]
    assert by_source["cen"]["author"]["missing"] == 1
    assert by_source["kohsantepheap"]["author"]["missing"] == 1


def test_validation_counts_invalid_records_without_repairing_them():
    bad = make_record("cen", "2", published_date="2025-02-30", author="")
    records = [make_record("cen", "1"), bad, make_record("dapnews", "3")]

    val = eda.validation_stats(records)

    assert (val["valid"], val["invalid"]) == (2, 1)
    assert val["by_source"] == {"dapnews": {"records": 1, "invalid": 0}, "cen": {"records": 2, "invalid": 1}}
    assert set(val["errors_by_field"]) == {"published_date", "author"}
    assert val["errors_by_field"]["author"]["example"].startswith("cen_2: ")
    assert bad["published_date"] == "2025-02-30" and bad["author"] == ""  # untouched


# ---------------------------------------------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------------------------------------------


def test_duplicate_stats_count_groups_and_excess_records():
    records = [
        make_record("cen", "1", title="A", body="same body"),
        make_record("cen", "1", title="B", body="same body"),  # same doc_id and url as the first
        make_record("cen", "2", title="A", body="same body"),
        make_record("dapnews", "5", title="A", body="other"),
        make_record("cen", "3", title="C", body="unique"),
    ]
    original = [dict(r) for r in records]

    dup = eda.duplicate_stats(records)

    assert (dup["doc_id"]["groups"], dup["doc_id"]["excess_records"]) == (1, 1)
    assert (dup["url (raw)"]["groups"], dup["url (raw)"]["excess_records"]) == (1, 1)
    assert (dup["title"]["groups"], dup["title"]["excess_records"]) == (1, 2)
    assert dup["title"]["examples"] == [{"doc_ids": ["cen_1", "cen_2", "dap_5"], "sources": ["dapnews", "cen"]}]
    assert (dup["body"]["groups"], dup["body"]["excess_records"]) == (1, 2)
    assert (dup["title + body"]["groups"], dup["title + body"]["excess_records"]) == (1, 1)
    assert records == original  # measurement only: nothing removed or changed


def test_normalized_url_duplicates_use_the_existing_helper():
    records = [
        make_record("cen", "1", url="https://cen.com.kh/article/1"),
        make_record("cen", "2", url="HTTPS://CEN.com.kh/article/1/#top"),
    ]
    dup = eda.duplicate_stats(records)
    assert dup["url (raw)"]["groups"] == 0
    assert dup["url (normalize_url)"]["groups"] == 1


def test_www_hosts_are_reported_but_not_merged():
    records = [
        make_record("cen", "1", url="https://cen.com.kh/archives/1.html"),
        make_record("cen", "2", url="https://www.cen.com.kh/archives/1.html"),
        make_record("cen", "3", url="https://www.cen.com.kh/archives/3.html"),
        make_record("dapnews", "4"),
    ]
    hosts = eda.url_host_stats(records)
    assert hosts["by_source"]["cen"] == {"www.cen.com.kh": 2, "cen.com.kh": 1}
    assert hosts["www_variants"] == {"cen": ["cen.com.kh", "www.cen.com.kh"]}
    assert eda.duplicate_stats(records)["url (normalize_url)"]["groups"] == 0  # not treated as duplicates


def test_empty_values_are_not_reported_as_duplicates():
    records = [make_record("cen", "1", title=""), make_record("cen", "2", title="")]
    assert eda.duplicate_stats(records)["title"]["groups"] == 0


# ---------------------------------------------------------------------------------------------------------------
# Lengths and dates
# ---------------------------------------------------------------------------------------------------------------


def test_length_stats_use_code_points_and_body_bins():
    records = [
        make_record("cen", "1", title="ក្រុ", body="x" * 150),  # 4 code points, 1 visible cluster
        make_record("cen", "2", title="abcdef", body="x" * 700),
        make_record("dapnews", "3", title="", body="x" * 2500),
    ]
    lengths = eda.length_stats(records)
    title, body = lengths["title"]["overall"], lengths["body"]["overall"]

    assert (title["count"], title["empty_or_null"], title["min"], title["max"]) == (2, 1, 4, 6)
    assert (title["mean"], title["median"]) == (5.0, 5.0)
    assert "bins" not in title
    assert body["bins"] == {"<200": 1, "200-499": 0, "500-999": 1, "1,000-1,999": 0, "2,000+": 1}
    assert lengths["body"]["by_source"]["dapnews"]["max"] == 2500


def test_date_stats_count_missing_invalid_and_years():
    records = [
        make_record("cen", "1", published_date="2024-03-01"),
        make_record("cen", "2", published_date="2026-03-15"),
        make_record("cen", "3", published_date=None),
        make_record("cen", "4", published_date="2025-02-30"),  # not a real date
        make_record("cen", "5", published_date="15/03/2025"),  # wrong format
        make_record("dapnews", "6", published_date="2026-12-01"),
    ]
    dates = eda.date_stats(records)
    d = dates["overall"]

    assert (d["with_date"], d["missing"], d["invalid"]) == (3, 1, 2)
    assert (d["earliest"], d["latest"]) == ("2024-03-01", "2026-12-01")
    assert d["by_year"] == {2024: 1, 2026: 2}
    assert dates["by_source"]["dapnews"]["by_year"] == {2026: 1}


# ---------------------------------------------------------------------------------------------------------------
# Unicode, script and repeated paragraphs
# ---------------------------------------------------------------------------------------------------------------


def test_unicode_stats_count_invisible_characters_per_source():
    records = [
        make_record("cen", "1", title=f"ក{ZWSP}ខ", body=f"គ{ZWSP}ឃ{ZWSP}{NBSP}ង"),
        make_record("dapnews", "2", title=f"ច{LRM}", body="English only text"),
        make_record("cen", "3", body=f"ក{ZWSP}"),
    ]
    u = eda.unicode_stats(records)

    assert u["overall"]["invisible"]["ZWSP"] == {"occurrences": 4, "articles": 2}
    assert u["overall"]["invisible"]["NBSP"] == {"occurrences": 1, "articles": 1}
    assert u["overall"]["invisible"]["LRM"] == {"occurrences": 1, "articles": 1}
    assert u["overall"]["invisible"]["WJ"] == {"occurrences": 0, "articles": 0}
    assert u["by_source"]["cen"]["invisible"]["ZWSP"]["occurrences"] == 4
    assert u["by_source"]["dapnews"]["invisible"]["ZWSP"]["occurrences"] == 0


def test_unicode_checks_whitespace_digits_nfc_and_paragraphs():
    decomposed = "e\u0301"  # e + combining acute accent: not NFC
    records = [
        make_record("cen", "1", title=f"{ZWSP}ចំណងជើង", body=f"ក\n{ZWSP}\n\nខ\tគ  ឃ ២០២៦"),
        make_record("cen", "2", title="ok", body=decomposed),
    ]
    checks = eda.unicode_stats(records)["overall"]["checks"]

    assert (checks["tab_articles"], checks["repeated_space_articles"]) == (1, 1)
    assert checks["title_edge_space_or_invisible"] == 1
    assert (checks["khmer_digit_articles"], checks["khmer_digit_occurrences"]) == (1, 4)
    assert checks["not_nfc_articles"] == 1
    assert (checks["empty_paragraphs"], checks["empty_looking_paragraphs"]) == (1, 1)
    assert checks["articles_with_blank_paragraphs"] == 1
    assert records[1]["body"] == decomposed  # nothing normalized


def test_script_classification():
    assert eda.script_class("ខ្មែរ") == "khmer_only"
    assert eda.script_class("ខ្មែរ ASEAN") == "khmer_and_latin"
    assert eda.script_class("Café") == "latin_only"
    assert eda.script_class("123 !") == "neither"
    assert eda.script_class("") == "neither"
    records = [make_record("cen", "1", body="ខ្មែរ"), make_record("dapnews", "2", body="English")]
    scripts = eda.unicode_stats(records)["overall"]["body_scripts"]
    assert scripts == {"khmer_only": 1, "khmer_and_latin": 0, "latin_only": 1, "neither": 0}


def test_repeated_paragraphs_counted_once_per_article_and_limited():
    credit = "អត្ថបទ៖ អ្នកយកព័ត៌មាន"
    records = [make_record("cen", str(i), body=f"ខ្លឹមសារ {i}\n{credit}\n{credit}") for i in range(6)]
    for n in range(7):  # 7 more repeated paragraphs, each in exactly 5 articles
        records += [make_record("dapnews", f"{n}{i}", body=f"line {n}") for i in range(5)]

    rep = eda.repeated_paragraph_stats(records)

    assert rep["distinct"] == 8
    assert rep["top"][0] == {"text": credit, "articles": 6, "sources": ["cen"]}  # twice per body, counted once
    assert [t["text"] for t in rep["top"][1:]] == ["line 0", "line 1", "line 2", "line 3"]
    assert len(rep["top"]) == eda.REPEATED_EXAMPLES


# ---------------------------------------------------------------------------------------------------------------
# Report and CLI
# ---------------------------------------------------------------------------------------------------------------

HEADINGS = [
    "# Raw Corpus EDA",
    "## 1. Executive Summary",
    "## 2. Dataset Overview",
    "## 3. Data Quality",
    "## 4. Exact Duplicate Analysis",
    "## 5. Text Length Analysis",
    "## 6. Publication Date Analysis",
    "## 7. Unicode and Text Quality",
    "## 8. Key Findings and Recommendations",
]


def test_report_has_exactly_the_eight_sections_and_shows_invisible_chars():
    records = [
        make_record("cen", "1", body=f"ក{ZWSP}ខ"),
        make_record("cen", "2", body=f"ក{ZWSP}ខ"),
        make_record("kohsantepheap", "3", author=None),
    ]
    report = eda.render_markdown_report(eda.analyze_raw_data(records))

    positions = [report.index(h) for h in HEADINGS]
    assert positions == sorted(positions)
    assert report.count("\n## ") == 8
    assert "Category" not in report and "outlink hosts" not in report  # removed sections stay removed
    assert ZWSP not in report  # invisible characters are written as escapes
    assert "`cen_1`, `cen_2`" in report  # duplicate-body example doc_ids
    assert "kohsantepheap 1" in report  # missing author per source


def test_empty_dataset_produces_a_report():
    stats = eda.analyze_raw_data([])
    assert stats["overview"]["total"] == 0
    assert stats["lengths"]["body"]["overall"]["median"] is None
    report = eda.render_markdown_report(stats)
    assert all(h in report for h in HEADINGS)


def test_report_is_reproducible():
    records = [make_record("cen", str(i), title=f"t{i % 2}") for i in range(5)]
    first = eda.render_markdown_report(eda.analyze_raw_data(records))
    assert first == eda.render_markdown_report(eda.analyze_raw_data(records))


def test_write_report_uses_utf8_and_lf(tmp_path):
    out = eda.write_report(eda.analyze_raw_data([make_record()]), tmp_path / "nested" / "raw_eda.md")
    data = out.read_bytes()
    assert b"\r\n" not in data
    assert data.decode("utf-8").startswith("# Raw Corpus EDA")


def test_main_writes_report_from_given_files(tmp_path, capsys):
    cen = write_site(tmp_path, "cen", [make_record("cen", "1"), make_record("cen", "2")])
    dap = write_site(tmp_path, "dapnews", [make_record("dapnews", "1")])
    out = tmp_path / "report.md"

    assert eda.main(["--raw", str(cen), str(dap), "--out", str(out)]) == 0

    report = out.read_text(encoding="utf-8")
    assert "`raw_cen.jsonl`" in report and "`raw_dapnews.jsonl`" in report
    assert "**Articles:** 3 " in report
    assert "Raw EDA: 3 articles" in capsys.readouterr().out


def test_main_reports_missing_file(tmp_path, capsys):
    out = tmp_path / "report.md"
    assert eda.main(["--raw", str(tmp_path / "raw_cen.jsonl"), "--out", str(out)]) == 1
    assert "not found" in capsys.readouterr().err
    assert not out.exists()


def test_zero_width_config_check_counts_empty_entries():
    assert eda.zero_width_config_check({"zero_width": {"chars": ["", ZWSP, ""]}}) == {"total": 3, "empty": 2}
