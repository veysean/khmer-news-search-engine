import json

import pytest

from indexing.inverted_index import InvertedIndex, Posting


def test_add_document():
    index = InvertedIndex()

    index.add_document(
        "doc1",
        ["khmer", "news", "khmer", "sports", "khmer"],
    )

    assert index.num_docs == 1
    assert index.doc_len("doc1") == 5
    assert index.postings("khmer") == [
        Posting(
            doc_id="doc1",
            tf=3,
            positions=(0, 2, 4),
        )
    ]


def test_postings_sorted_by_doc_id():
    index = InvertedIndex()

    index.add_document("doc3", ["khmer", "news"])
    index.add_document("doc1", ["khmer", "sports"])
    index.add_document("doc2", ["khmer", "technology"])

    postings = index.postings("khmer")

    assert [posting.doc_id for posting in postings] == [
        "doc1",
        "doc2",
        "doc3",
    ]


def test_document_frequency():
    index = InvertedIndex()

    index.add_document("doc1", ["khmer", "news", "khmer"])
    index.add_document("doc2", ["khmer", "sports"])
    index.add_document("doc3", ["news", "technology"])

    assert index.df("khmer") == 2
    assert index.df("news") == 2
    assert index.df("sports") == 1
    assert index.df("unknown") == 0


def test_document_lengths_and_average():
    index = InvertedIndex()

    index.add_document("doc1", ["khmer", "news", "sports"])
    index.add_document("doc2", ["khmer", "technology"])
    index.add_document("doc3", ["news", "sports", "technology", "khmer"])

    assert index.doc_len("doc1") == 3
    assert index.doc_len("doc2") == 2
    assert index.doc_len("doc3") == 4

    assert index.doc_len("unknown") == 0
    assert index.num_docs == 3
    assert index.avgdl == 3.0


def test_doc_ids_and_vocabulary():
    index = InvertedIndex()

    index.add_document("doc3", ["khmer", "news"])
    index.add_document("doc1", ["sports", "khmer"])
    index.add_document("doc2", ["technology", "news"])

    assert index.doc_ids == ["doc1", "doc2", "doc3"]

    assert index.vocabulary() == [
        "khmer",
        "news",
        "sports",
        "technology",
    ]

    assert index.num_docs == 3


def test_duplicate_document_id():
    index = InvertedIndex()

    index.add_document("doc1", ["khmer", "news"])

    with pytest.raises(ValueError):
        index.add_document("doc1", ["sports", "technology"])

    assert index.num_docs == 1
    assert index.doc_len("doc1") == 2


def test_save_and_load(tmp_path):
    index = InvertedIndex(tokenizer="khmernltk")

    index.add_document("doc1", ["khmer", "news", "khmer"])
    index.add_document("doc2", ["technology", "news"])

    file_path = tmp_path / "test_index.json"

    index.save(file_path)

    loaded_index = InvertedIndex.load(file_path)

    assert loaded_index.tokenizer == "khmernltk"
    assert loaded_index.num_docs == 2
    assert loaded_index.doc_ids == ["doc1", "doc2"]
    assert loaded_index.doc_len("doc1") == 3
    assert loaded_index.df("news") == 2
    assert loaded_index.postings("khmer") == index.postings("khmer")
    assert loaded_index.vocabulary() == index.vocabulary()


def test_empty_index():
    index = InvertedIndex()

    assert index.num_docs == 0
    assert index.doc_ids == []
    assert index.vocabulary() == []
    assert index.avgdl == 0.0
    assert index.postings("unknown") == []
    assert index.df("unknown") == 0


def assert_same_index(a, b):
    """Every observable part of two indexes is equal."""
    assert a.tokenizer == b.tokenizer
    assert a.doc_ids == b.doc_ids
    assert a.num_docs == b.num_docs
    assert a.avgdl == b.avgdl
    assert a.vocabulary() == b.vocabulary()
    for doc_id in a.doc_ids:
        assert a.doc_len(doc_id) == b.doc_len(doc_id)
    for term in a.vocabulary():
        assert a.postings(term) == b.postings(term)
        assert a.df(term) == b.df(term)


def test_khmer_tokens():
    index = InvertedIndex(tokenizer="khmernltk")

    index.add_document("km1", ["សេដ្ឋកិច្ច", "កម្ពុជា", "សេដ្ឋកិច្ច", "ព័ត៌មាន", "សេដ្ឋកិច្ច"])
    index.add_document("km2", ["កម្ពុជា", "កីឡា"])

    assert index.postings("សេដ្ឋកិច្ច") == [Posting(doc_id="km1", tf=3, positions=(0, 2, 4))]
    assert index.postings("កម្ពុជា") == [
        Posting(doc_id="km1", tf=1, positions=(1,)),
        Posting(doc_id="km2", tf=1, positions=(0,)),
    ]
    assert index.df("កម្ពុជា") == 2
    assert index.df("ព័ត៌មាន") == 1
    assert index.doc_len("km1") == 5
    assert index.vocabulary() == sorted(["សេដ្ឋកិច្ច", "កម្ពុជា", "ព័ត៌មាន", "កីឡា"])
    # A Khmer sub-string of an indexed term is a different term
    assert index.postings("សេដ្ឋ") == []


def test_khmer_save_writes_readable_utf8(tmp_path):
    index = InvertedIndex(tokenizer="khmernltk")
    index.add_document("km1", ["សេដ្ឋកិច្ច", "កម្ពុជា"])

    file_path = tmp_path / "index.json"
    index.save(file_path)

    text = file_path.read_text(encoding="utf-8")
    assert "សេដ្ឋកិច្ច" in text  # ensure_ascii=False: not \\u escapes
    assert_same_index(InvertedIndex.load(file_path), index)


def test_empty_document():
    index = InvertedIndex()

    index.add_document("empty", [])

    assert index.num_docs == 1
    assert index.doc_ids == ["empty"]
    assert index.doc_len("empty") == 0
    assert index.vocabulary() == []
    assert index.avgdl == 0.0


def test_avgdl_counts_empty_document():
    index = InvertedIndex()

    index.add_document("doc1", ["khmer", "news", "sports"])
    index.add_document("doc2", ["khmer"])
    index.add_document("empty", [])

    assert index.num_docs == 3
    assert index.avgdl == pytest.approx((3 + 1 + 0) / 3)


def test_duplicate_document_id_does_not_modify_index():
    index = InvertedIndex()
    index.add_document("doc1", ["khmer", "news"])
    vocabulary = index.vocabulary()
    postings = {term: index.postings(term) for term in vocabulary}

    with pytest.raises(ValueError):
        index.add_document("doc1", ["khmer", "brand_new_term"])

    assert index.vocabulary() == vocabulary
    assert {term: index.postings(term) for term in vocabulary} == postings
    assert index.postings("brand_new_term") == []
    assert index.doc_ids == ["doc1"]
    assert index.doc_len("doc1") == 2
    assert index.avgdl == 2.0


def test_postings_stay_sorted_with_out_of_order_ids():
    index = InvertedIndex()

    # Mix of in-order (append) and out-of-order (insert) additions
    for doc_id in ["doc5", "doc2", "doc8", "doc1", "doc9", "doc3"]:
        index.add_document(doc_id, ["shared", doc_id, "shared"])

    postings = index.postings("shared")
    assert [p.doc_id for p in postings] == ["doc1", "doc2", "doc3", "doc5", "doc8", "doc9"]
    assert all(p.tf == 2 and p.positions == (0, 2) for p in postings)
    assert index.df("shared") == 6


def test_postings_returns_copy():
    index = InvertedIndex()
    index.add_document("doc1", ["khmer", "news"])
    index.add_document("doc2", ["khmer"])

    returned = index.postings("khmer")
    returned.append(Posting(doc_id="ghost", tf=1, positions=(0,)))
    returned.sort(key=lambda p: p.doc_id, reverse=True)
    del returned[0]
    index.postings("unknown").append(Posting(doc_id="ghost", tf=1, positions=(0,)))

    assert index.postings("khmer") == [
        Posting(doc_id="doc1", tf=1, positions=(0,)),
        Posting(doc_id="doc2", tf=1, positions=(0,)),
    ]
    assert index.df("khmer") == 2
    assert index.postings("unknown") == []
    assert index.df("unknown") == 0
    assert index.vocabulary() == ["khmer", "news"]
    assert index.doc_ids == ["doc1", "doc2"]
    assert index.num_docs == 2
    assert index.avgdl == 1.5


def test_save_and_load_all_terms(tmp_path):
    index = InvertedIndex(tokenizer="khmernltk")
    index.add_document("doc3", ["កម្ពុជា", "news", "កម្ពុជា"])
    index.add_document("doc1", ["khmer", "news", "khmer", "sports", "khmer"])
    index.add_document("empty", [])
    index.add_document("doc2", ["សេដ្ឋកិច្ច", "news"])

    file_path = tmp_path / "nested" / "index.json"
    index.save(file_path)
    loaded_index = InvertedIndex.load(file_path)

    assert_same_index(loaded_index, index)
    assert all(type(p.positions) is tuple for t in loaded_index.vocabulary() for p in loaded_index.postings(t))

    # A loaded index keeps working: duplicates rejected, new docs inserted in order
    with pytest.raises(ValueError):
        loaded_index.add_document("doc1", ["x"])
    loaded_index.add_document("doc0", ["news"])
    assert [p.doc_id for p in loaded_index.postings("news")] == ["doc0", "doc1", "doc2", "doc3"]


def test_load_indented_json_from_earlier_save(tmp_path):
    """Indexes saved before compact separators (indent=2) still load."""
    data = {
        "tokenizer": "whitespace",
        "doc_len": {"doc1": 3, "doc2": 1},
        "postings": {
            "khmer": [
                {"doc_id": "doc1", "tf": 2, "positions": [0, 2]},
                {"doc_id": "doc2", "tf": 1, "positions": [0]},
            ],
            "news": [{"doc_id": "doc1", "tf": 1, "positions": [1]}],
        },
    }
    file_path = tmp_path / "old.json"
    file_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    expected = InvertedIndex.build({"doc1": ["khmer", "news", "khmer"], "doc2": ["khmer"]})
    assert_same_index(InvertedIndex.load(file_path), expected)


def test_build_matches_add_document():
    docs = {
        "doc2": ["កម្ពុជា", "news"],
        "doc1": ["khmer", "កម្ពុជា", "khmer"],
        "empty": [],
    }

    built = InvertedIndex.build(docs, tokenizer="khmernltk")

    manual = InvertedIndex(tokenizer="khmernltk")
    for doc_id, tokens in docs.items():
        manual.add_document(doc_id, tokens)

    assert_same_index(built, manual)
    assert built.tokenizer == "khmernltk"
    assert built.doc_ids == ["doc1", "doc2", "empty"]
    assert built.postings("khmer") == [Posting(doc_id="doc1", tf=2, positions=(0, 2))]


def test_build_empty_mapping():
    index = InvertedIndex.build({})
    assert index.num_docs == 0
    assert index.tokenizer == "whitespace"
