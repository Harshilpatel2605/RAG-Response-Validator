import re
from decimal import Decimal


_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])"
    r"(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?P<percent>%|\s*(?:percent|per\s+cent)\b)?"
    r"(?P<ordinal>st|nd|rd|th)?"
    r"(?!\w)",
    flags=re.IGNORECASE,
)


def extract_numeric_tokens(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("Numeric-check input must be a string.")

    tokens = []
    seen = set()
    for match in _NUMBER_PATTERN.finditer(text):
        number = Decimal(match.group("number").replace(",", ""))
        normalized = format(number.normalize(), "f")
        if "." in normalized:
            normalized = normalized.rstrip("0").rstrip(".")
        token = f"{normalized}%" if match.group("percent") else normalized
        if token not in seen:
            tokens.append(token)
            seen.add(token)
    return tokens


def find_missing_numbers(claim: str, evidence: list[str]) -> list[str]:
    claim_numbers = extract_numeric_tokens(claim)
    evidence_numbers = {
        number
        for passage in evidence
        for number in extract_numeric_tokens(passage)
    }
    return [number for number in claim_numbers if number not in evidence_numbers]
