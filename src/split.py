import re
from dataclasses import dataclass

import pysbd


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int
    end: int


_SEGMENTER = pysbd.Segmenter(language="en", clean=False, char_span=True)
_LIST_MARKER_ONLY = re.compile(r"(?:\d+[.)]|[•*+-])")


def split_sentences(text: str) -> list[Sentence]:
    if not isinstance(text, str):
        raise TypeError("Sentence-splitting input must be a string.")

    sentences = []
    for segment in _SEGMENTER.segment(text):
        start = segment.start
        end = segment.end
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1

        sentence = text[start:end]
        if not sentence or _LIST_MARKER_ONLY.fullmatch(sentence):
            continue
        sentences.append(Sentence(text=sentence, start=start, end=end))

    return sentences
