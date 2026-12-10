import pytest

from src.rrv.split import split_sentences


def test_split_sentences_handles_numbered_list_items_and_offsets():
    text = "1. First item.\n2. Second item!"

    sentences = split_sentences(text)

    assert [sentence.text for sentence in sentences] == [
        "1. First item.",
        "2. Second item!",
    ]
    assert [text[sentence.start : sentence.end] for sentence in sentences] == [
        sentence.text for sentence in sentences
    ]


def test_split_sentences_omits_standalone_list_markers():
    text = "1.\nFirst item.\n2.\nSecond item."

    sentences = split_sentences(text)

    assert [sentence.text for sentence in sentences] == ["First item.", "Second item."]
    assert [text[sentence.start : sentence.end] for sentence in sentences] == [
        sentence.text for sentence in sentences
    ]


def test_split_sentences_handles_abbreviations():
    text = "Dr. Smith left. The next sentence starts here."

    sentences = split_sentences(text)

    assert [sentence.text for sentence in sentences] == [
        "Dr. Smith left.",
        "The next sentence starts here.",
    ]


def test_split_sentences_rejects_non_string_input():
    with pytest.raises(TypeError, match="must be a string"):
        split_sentences(None)
