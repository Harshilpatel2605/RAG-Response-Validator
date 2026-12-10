import pytest

from src.rrv.chunk import chunk_text


def test_chunk_text_splits_long_sentences_with_word_overlap():
    chunks = chunk_text(
        "one two three four five six seven eight nine.",
        target_words=4,
        overlap_words=2,
    )

    assert chunks == [
        "one two three four",
        "three four five six",
        "five six seven eight",
        "seven eight nine.",
    ]


def test_chunk_text_prefers_sentence_boundaries_and_overlaps_sentences():
    text = "One has three words. Two also has three. Three here has three."

    chunks = chunk_text(text, target_words=8, overlap_words=4)

    assert chunks == [
        "One has three words. Two also has three.",
        "Two also has three. Three here has three.",
    ]


def test_chunk_text_validates_sizes():
    with pytest.raises(ValueError, match="target_words"):
        chunk_text("Text.", target_words=0)
    with pytest.raises(ValueError, match="overlap_words"):
        chunk_text("Text.", target_words=5, overlap_words=5)
