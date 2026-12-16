import pytest

from src.rrv.signals.numbers import extract_numeric_tokens, find_missing_numbers


def test_extract_numeric_tokens_normalizes_format_and_percent_words():
    assert extract_numeric_tokens("1,000; 1000.00; 25 percent; 25%.") == [
        "1000",
        "25%",
    ]


def test_find_missing_numbers_compares_numeric_tokens_not_substrings():
    assert find_missing_numbers("The code is 12.", ["The code is 312."]) == ["12"]
    assert find_missing_numbers("The rate is 25%.", ["The rate is 25 percent."]) == []


def test_numeric_check_rejects_non_string_inputs():
    with pytest.raises(TypeError, match="must be a string"):
        extract_numeric_tokens(None)

    with pytest.raises(TypeError, match="must be a string"):
        find_missing_numbers("There are 2.", [None])
