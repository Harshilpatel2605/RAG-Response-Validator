import pytest

from src.chunk import chunk_text, chunk_text_with_offsets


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


def test_chunk_offsets_identify_repeated_text_at_its_actual_source_location():
    text = "Repeated statement.\nDifferent statement.\nRepeated statement."

    chunks = chunk_text_with_offsets(text, target_words=2, overlap_words=0)

    assert [chunk.text for chunk in chunks] == [
        "Repeated statement.",
        "Different statement.",
        "Repeated statement.",
    ]
    assert text[chunks[0].start : chunks[0].end] == chunks[0].text
    assert text[chunks[2].start : chunks[2].end] == chunks[2].text
    assert chunks[0].start != chunks[2].start


def test_chunk_offsets_track_sentence_overlap_and_word_windows():
    sentence_text = "One has three words. Two also has three. Three here has three."
    sentence_chunks = chunk_text_with_offsets(
        sentence_text,
        target_words=8,
        overlap_words=4,
    )
    long_text = "one two three four five six seven eight nine."
    word_chunks = chunk_text_with_offsets(
        long_text,
        target_words=4,
        overlap_words=2,
    )

    assert all(
        " ".join(sentence_text[chunk.start : chunk.end].split())
        == " ".join(chunk.text.split())
        for chunk in sentence_chunks
    )
    assert all(
        " ".join(long_text[chunk.start : chunk.end].split())
        == " ".join(chunk.text.split())
        for chunk in word_chunks
    )


def test_chunk_offsets_preserve_omitted_fragments_inside_chunk_span():
    text = "Paper title, 2024. Next author starts here."

    chunks = chunk_text_with_offsets(text, target_words=20, overlap_words=0)

    assert len(chunks) == 1
    assert " ".join(text[chunks[0].start : chunks[0].end].split()) == chunks[0].text
    assert "2024." in chunks[0].text


def test_chunk_offsets_break_at_blank_lines_not_single_newlines():
    text = (
        "End of essay one.\nStill essay one line.\n"
        " \n"
        "ESSAY #2 - Start of essay two."
    )

    chunks = chunk_text_with_offsets(text, target_words=150, overlap_words=40)

    assert [chunk.text for chunk in chunks] == [
        "End of essay one. Still essay one line.",
        "ESSAY #2 - Start of essay two.",
    ]
    assert all(
        " ".join(text[chunk.start : chunk.end].split()) == chunk.text
        for chunk in chunks
    )
