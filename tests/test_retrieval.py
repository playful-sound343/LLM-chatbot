from pathlib import Path

import pytest
from conftest import write_doc

from seniorcare.chunking import chunk_corpus, chunk_document
from seniorcare.index import HybridIndex, IndexNotReadyError, build_index, fts_query

REPO_CORPUS = Path(__file__).parents[1] / "corpus"


def test_chunks_stay_within_sections_and_overlap(tmp_path: Path) -> None:
    paragraphs = "\n\n".join(f"p{i} " + "word " * 29 for i in range(6))
    path = write_doc(tmp_path, "doc", "Title", f"## First\n\n{paragraphs}\n\n## Second\n\nshort text")
    chunks = chunk_document(path, max_words=70, overlap_words=30)
    first = [c for c in chunks if c.section == "First"]
    assert all(len(c.text.split()) <= 70 for c in chunks)
    assert first[0].text.split("\n")[-1] == first[1].text.split("\n")[0]
    assert [c.text for c in chunks if c.section == "Second"] == ["short text"]
    assert chunks[0].embedding_text.startswith("Title | First\n")


def test_long_paragraph_is_split_without_losing_words(tmp_path: Path) -> None:
    body = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_document(write_doc(tmp_path, "d", "T", body), max_words=100, overlap_words=0)
    assert " ".join(c.text for c in chunks).split() == body.split()


def test_document_without_front_matter_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "bad.md").write_text("no metadata", encoding="utf-8")
    with pytest.raises(ValueError, match="front matter"):
        chunk_corpus(tmp_path)


def test_shipped_corpus_keeps_essential_content() -> None:
    chunks = chunk_corpus(REPO_CORPUS)
    text = "\n".join(c.text for c in chunks)
    # Regressions found during development: dropped callouts and unlabelled doses.
    assert "Sudden numbness or weakness in the face" in text
    assert "Potassium, Women Age 51+" in text
    assert all(c.source_url.startswith("https://www.nia.nih.gov/") for c in chunks)


def test_fts_query_cannot_inject_syntax() -> None:
    assert fts_query('fall" OR * NEAR(x) -') == '"fall" OR "near" OR "x"'
    assert fts_query("the and of") == ""


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_each_mode_finds_the_matching_document(index: HybridIndex, mode: str) -> None:
    vector = [1.0, 0, 0, 0, 0, 0, 0, 0.01]
    hits = index.search("how to avoid a fall", vector, mode=mode, top_k=2)  # type: ignore[arg-type]
    assert hits[0].chunk.doc_id == "falls"


def test_bm25_keeps_devanagari_words_whole(index: HybridIndex) -> None:
    hits = index.search("नींद", [0.0] * 7 + [1.0], mode="bm25")
    assert [h.chunk.doc_id for h in hits] == ["hindi"]
    # With the default tokenizer vowel signs split words, so this fragment would match.
    assert index.search("द", [0.0] * 7 + [1.0], mode="bm25") == []


def test_dimension_mismatch_is_reported(index: HybridIndex) -> None:
    with pytest.raises(IndexNotReadyError, match="size"):
        index.search("x", [1.0, 0.0])


async def test_changing_embedding_model_requires_reingest(settings, model) -> None:
    await build_index(settings, model)
    with pytest.raises(IndexNotReadyError, match="Re-run ingest"):
        HybridIndex(settings.index_path, "another-model")


def test_missing_index_is_reported(tmp_path: Path) -> None:
    with pytest.raises(IndexNotReadyError, match="ingest"):
        HybridIndex(tmp_path / "none.db", "bge-m3")
