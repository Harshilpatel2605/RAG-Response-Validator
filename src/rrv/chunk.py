from .split import split_sentences


def _word_windows(words: list[str], target_words: int, overlap_words: int) -> list[str]:
    stride = target_words - overlap_words
    chunks = []
    for start in range(0, len(words), stride):
        chunk_words = words[start : start + target_words]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if start + target_words >= len(words):
            break
    return chunks


def chunk_text(
    text: str, target_words: int = 200, overlap_words: int = 40
) -> list[str]:
    if target_words < 1:
        raise ValueError("target_words must be at least 1.")
    if overlap_words < 0 or overlap_words >= target_words:
        raise ValueError("overlap_words must be between 0 and target_words - 1.")
    if not text.strip():
        return []

    sentences = split_sentences(text)
    if not sentences:
        return [text.strip()]

    chunks = []
    current_sentences = []
    current_word_count = 0

    def flush_current() -> None:
        nonlocal current_sentences, current_word_count
        if current_sentences:
            chunks.append(" ".join(current_sentences))
            current_sentences = []
            current_word_count = 0

    for sentence in sentences:
        words = sentence.text.split()
        if len(words) > target_words:
            flush_current()
            chunks.extend(_word_windows(words, target_words, overlap_words))
            continue

        if current_sentences and current_word_count + len(words) > target_words:
            previous_sentences = current_sentences
            flush_current()

            overlap = []
            overlap_count = 0
            for previous in reversed(previous_sentences):
                previous_word_count = len(previous.split())
                if (
                    overlap_count + previous_word_count > overlap_words
                    or overlap_count + previous_word_count + len(words) > target_words
                ):
                    break
                overlap.insert(0, previous)
                overlap_count += previous_word_count
            current_sentences = overlap
            current_word_count = overlap_count

        current_sentences.append(sentence.text)
        current_word_count += len(words)

    flush_current()
    return chunks
