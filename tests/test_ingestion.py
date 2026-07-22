import pytest

from pattern_learner.ingestion import state
from pattern_learner.ingestion.extractors import extract_from_txt, _clean_text


@pytest.fixture()
def isolated_state_db(tmp_path, monkeypatch):
    db_path = tmp_path / "state_test.sqlite3"
    monkeypatch.setattr(state, "STATE_DB", db_path)
    return db_path


def test_clean_text_rejoins_hyphenated_linebreaks():
    raw = "This is an exam-\nple of hyphenation."
    assert "example" in _clean_text(raw)


def test_clean_text_preserves_paragraph_breaks():
    raw = "Paragraph one.\n\nParagraph two."
    cleaned = _clean_text(raw)
    assert "\n\n" in cleaned


def test_extract_from_txt(tmp_path):
    p = tmp_path / "sample.txt"
    p.write_text("Hello   world.\nSecond line.", encoding="utf-8")
    text = extract_from_txt(p)
    assert "Hello world." in text


def test_state_hash_dedup(tmp_path, isolated_state_db):
    p = tmp_path / "doc.txt"
    p.write_text("some content", encoding="utf-8")
    h = state.hash_file(p)

    assert not state.is_ingested(h)
    state.mark_ingested(h, p, char_count=12)
    assert state.is_ingested(h)
    assert state.count_ingested() == 1


def test_state_hash_changes_with_content(tmp_path, isolated_state_db):
    p1 = tmp_path / "a.txt"
    p1.write_text("version one", encoding="utf-8")
    p2 = tmp_path / "b.txt"
    p2.write_text("version two", encoding="utf-8")
    assert state.hash_file(p1) != state.hash_file(p2)
