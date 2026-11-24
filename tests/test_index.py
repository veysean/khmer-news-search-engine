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
