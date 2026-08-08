"""Tests for the corpus fetcher's cleaning stage.

The network call itself isn't tested (it isn't ours to assert on); what
matters here is that whatever comes back is reduced to plain prose, because
that text goes straight into the training corpus and the grammar DB.
"""
from pattern_learner.ingestion import fetch


def test_stop_section_truncates_article():
    text = (
        "Water is a clear liquid that has no taste or smell.\n\n"
        "== References ==\n\n"
        "Smith, J. 2001. A book about water. Some Publisher.\n"
    )
    cleaned = fetch.clean_article(text)
    assert "Water is a clear liquid" in cleaned
    assert "Some Publisher" not in cleaned


def test_headings_are_dropped_but_prose_kept():
    text = (
        "Bees are flying insects that collect pollen from flowers.\n\n"
        "== Life cycle ==\n\n"
        "A young bee grows inside a cell in the hive until it is ready.\n"
    )
    cleaned = fetch.clean_article(text)
    assert "== Life cycle ==" not in cleaned
    assert "Life cycle" not in cleaned
    assert "A young bee grows" in cleaned


def test_fragments_and_table_rows_are_dropped():
    # List debris and numeric rows would otherwise teach the model sentence
    # shapes that aren't sentences.
    assert not fetch._is_prose("Sand")
    assert not fetch._is_prose("1990 1991 1992 1993 1994 1995 12.4 13.1 14.0")
    assert not fetch._is_prose("a lowercase fragment with no full stop")
    assert fetch._is_prose("Bees can be found on all continents except Antarctica.")


def test_paragraph_breaks_survive_cleaning():
    text = "The sun is a star at the centre of our solar system.\n\nIt gives the earth light and heat every day.\n"
    cleaned = fetch.clean_article(text)
    assert "\n\n" in cleaned


def test_slugify_makes_safe_filenames():
    assert fetch._slugify("Human body") == "human_body"
    assert fetch._slugify("Letter (alphabet)") == "letter_alphabet"


def test_topics_are_unique():
    assert len(fetch.TOPICS) == len(set(fetch.TOPICS))
