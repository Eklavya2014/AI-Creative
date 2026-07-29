"""
Tests for copy-rate measurement.

This metric exists to answer one question honestly: is the model composing
text or reciting the corpus? The tests pin both ends -- text lifted straight
from the corpus must register as copied, and text built from unrelated
words must not.
"""
from pattern_learner.novelty import CorpusIndex, measure_novelty

CORPUS = (
    "Photosynthesis is a process used by plants to convert light energy into "
    "chemical energy. The process occurs in the chloroplasts of plant cells. "
    "Water evaporates from the ocean surface and condenses into clouds, which "
    "later release precipitation over land and sea."
)


def test_verbatim_copy_is_detected():
    index = CorpusIndex(CORPUS, n=8)
    copied = "Photosynthesis is a process used by plants to convert light energy into chemical energy."
    report = measure_novelty(copied, index)
    assert report.copy_rate > 0.9
    assert report.longest_copy_run >= 12
    assert "MEMORIZED" in report.verdict() or "MOSTLY COPIED" in report.verdict()


def test_unrelated_text_registers_as_novel():
    index = CorpusIndex(CORPUS, n=8)
    novel = "Quantum chromodynamics describes interactions between quarks and gluons inside hadrons."
    report = measure_novelty(novel, index)
    assert report.copy_rate == 0.0
    assert report.longest_copy_run < 4
    assert "NOVEL" in report.verdict()


def test_longest_run_finds_the_actual_copied_span():
    index = CorpusIndex(CORPUS, n=8)
    mixed = ("Researchers noted that water evaporates from the ocean surface and "
             "condenses into clouds, though the mechanism varies by region.")
    report = measure_novelty(mixed, index)
    assert report.longest_copy_run >= 10
    assert "evaporates from the ocean surface" in report.longest_copy_text


def test_novelty_is_complement_of_copy_rate():
    index = CorpusIndex(CORPUS, n=8)
    report = measure_novelty("The process occurs in the chloroplasts of plant cells.", index)
    assert abs(report.novelty - (1.0 - report.copy_rate)) < 1e-9


def test_short_text_is_not_judged():
    index = CorpusIndex(CORPUS, n=8)
    report = measure_novelty("Too short.", index)
    assert report.total_ngrams == 0
    assert "too short" in report.verdict()


def test_case_and_punctuation_do_not_hide_copying():
    """Copying detection must not be defeated by capitalization or
    punctuation differences."""
    index = CorpusIndex(CORPUS, n=8)
    report = measure_novelty(
        "PHOTOSYNTHESIS IS A PROCESS USED BY PLANTS, TO CONVERT LIGHT ENERGY INTO CHEMICAL ENERGY!!",
        index,
    )
    assert report.longest_copy_run >= 8
