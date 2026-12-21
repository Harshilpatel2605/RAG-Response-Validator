from dataclasses import dataclass
import re

from .split import Sentence, split_sentences


@dataclass(frozen=True)
class TextChunk:
    text: str
    start: int
    end: int


def _word_windows(
    sentence: Sentence, target_words: int, overlap_words: int
) -> list[TextChunk]:
    words = list(re.finditer(r"\S+", sentence.text))
    stride = target_words - overlap_words
    chunks = []
    for start in range(0, len(words), stride):
        window = words[start : start + target_words]
        if not window:
            break
        chunks.append(
            TextChunk(
                text=" ".join(word.group() for word in window),
                start=sentence.start + window[0].start(),
                end=sentence.start + window[-1].end(),
            )
        )
        if start + target_words >= len(words):
            break
    return chunks


_PARAGRAPH_BREAK = re.compile(r"\r?\n[ \t]*\r?\n+")


def _chunk_paragraph_with_offsets(
    text: str,
    para_start: int,
    para_end: int,
    target_words: int,
    overlap_words: int,
) -> list[TextChunk]:
    para_text = text[para_start:para_end]
    if not para_text.strip():
        return []

    sentences = [
        Sentence(
            text=sentence.text,
            start=para_start + sentence.start,
            end=para_start + sentence.end,
        )
        for sentence in split_sentences(para_text)
    ]
    if not sentences:
        leading = len(para_text) - len(para_text.lstrip())
        stripped = para_text.strip()
        start = para_start + leading
        return [TextChunk(stripped, start, start + len(stripped))]

    chunks = []
    current_sentences: list[Sentence] = []
    current_word_count = 0

    def flush_current() -> None:
        nonlocal current_sentences, current_word_count
        if current_sentences:
            start = current_sentences[0].start
            end = current_sentences[-1].end
            chunks.append(
                TextChunk(
                    text=" ".join(text[start:end].split()),
                    start=start,
                    end=end,
                )
            )
            current_sentences = []
            current_word_count = 0

    for sentence in sentences:
        words = sentence.text.split()
        if len(words) > target_words:
            flush_current()
            chunks.extend(_word_windows(sentence, target_words, overlap_words))
            continue

        if current_sentences and current_word_count + len(words) > target_words:
            previous_sentences = current_sentences
            flush_current()

            overlap = []
            overlap_count = 0
            for previous in reversed(previous_sentences):
                previous_word_count = len(previous.text.split())
                if (
                    overlap_count + previous_word_count > overlap_words
                    or overlap_count + previous_word_count + len(words) > target_words
                ):
                    break
                overlap.insert(0, previous)
                overlap_count += previous_word_count
            current_sentences = overlap
            current_word_count = overlap_count

        current_sentences.append(sentence)
        current_word_count += len(words)

    flush_current()
    return chunks


def chunk_text_with_offsets(
    text: str, target_words: int = 200, overlap_words: int = 40
) -> list[TextChunk]:
    if target_words < 1:
        raise ValueError("target_words must be at least 1.")
    if overlap_words < 0 or overlap_words >= target_words:
        raise ValueError("overlap_words must be between 0 and target_words - 1.")
    if not text.strip():
        return []

    chunks: list[TextChunk] = []
    cursor = 0
    for separator in _PARAGRAPH_BREAK.finditer(text):
        chunks.extend(
            _chunk_paragraph_with_offsets(
                text,
                cursor,
                separator.start(),
                target_words,
                overlap_words,
            )
        )
        cursor = separator.end()
    chunks.extend(
        _chunk_paragraph_with_offsets(
            text,
            cursor,
            len(text),
            target_words,
            overlap_words,
        )
    )
    return chunks


def chunk_text(
    text: str, target_words: int = 200, overlap_words: int = 40
) -> list[str]:
    return [
        chunk.text
        for chunk in chunk_text_with_offsets(text, target_words, overlap_words)
    ]
