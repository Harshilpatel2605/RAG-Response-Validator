import math
import os
from pathlib import Path
from typing import Protocol, Any
from unittest.mock import patch


class MiniCheckScorer(Protocol):
    def score(
        self, docs: list[str], claims: list[str], chunk_size: int | None = None
    ) -> Any: ...


def load_minicheck(
    model_name: str, cache_dir: Path, batch_size: int = 16
) -> MiniCheckScorer:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import minicheck.inference as minicheck_inference
    from minicheck.minicheck import MiniCheck

    offload_dir = cache_dir / "offload"
    offload_dir.mkdir(parents=True, exist_ok=True)

    def add_offload_folder(loader: Any) -> Any:
        def load(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("offload_folder", str(offload_dir))
            return loader(*args, **kwargs)

        return load

    # MiniCheck hardcodes device_map="auto" without exposing offload_folder.
    with (
        patch.object(
            minicheck_inference.AutoModelForSeq2SeqLM,
            "from_pretrained",
            side_effect=add_offload_folder(
                minicheck_inference.AutoModelForSeq2SeqLM.from_pretrained
            ),
        ),
        patch.object(
            minicheck_inference.AutoModelForSequenceClassification,
            "from_pretrained",
            side_effect=add_offload_folder(
                minicheck_inference.AutoModelForSequenceClassification.from_pretrained
            ),
        ),
    ):
        return MiniCheck(
            model_name=model_name,
            cache_dir=str(cache_dir),
            batch_size=batch_size,
        )


def score_support(
    scorer: MiniCheckScorer,
    docs: list[str],
    claims: list[str],
    chunk_size: int | None = None,
) -> list[float]:
    if len(docs) != len(claims):
        raise ValueError("docs and claims must have the same length.")
    if not docs:
        return []

    result = scorer.score(docs=docs, claims=claims, chunk_size=chunk_size)
    if not isinstance(result, tuple) or len(result) != 4:
        raise RuntimeError("MiniCheck returned an unexpected score result.")

    _, support_probabilities, _, _ = result
    if len(support_probabilities) != len(claims):
        raise RuntimeError("MiniCheck returned a different number of scores than claims.")

    scores = [float(score) for score in support_probabilities]
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise RuntimeError("MiniCheck returned a support score outside the 0-1 range.")
    return scores
