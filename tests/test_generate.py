from types import SimpleNamespace

import pytest
from google.genai import types

from src.generate import AnswerGenerationError, GeminiAnswerGenerator


class FakeModels:
    def __init__(self):
        self.request = None
        self.response = SimpleNamespace(
            text="  Answer from evidence.  ",
            candidates=None,
        )

    def generate_content(self, *, model, contents, config):
        self.request = {
            "model": model,
            "contents": contents,
            "config": config,
        }
        return self.response


class FakeClient:
    def __init__(self):
        self.models = FakeModels()


def test_gemini_generator_uses_question_and_retrieved_evidence():
    client = FakeClient()
    generator = GeminiAnswerGenerator(
        client=client,
        model_name="test-model",
        temperature=0.0,
        max_tokens=128,
    )

    answer = generator.generate(
        "When does the library close?",
        ["The library closes at six."],
    )

    assert answer == "Answer from evidence."
    assert client.models.request["model"] == "test-model"
    assert "When does the library close?" in client.models.request["contents"]
    assert "The library closes at six." in client.models.request["contents"]
    prompt = client.models.request["contents"]
    assert "brief overview of the main points, usually in 2-4 sentences" in prompt
    assert "remove duplicate points and repeated openings" in prompt
    assert "Keep unrelated claims separate and each sentence easy to verify" in prompt
    assert "Preserve normative wording such as shall, should, and may" in prompt
    assert "do not imply this is a complete document summary" in prompt
    assert client.models.request["config"].temperature == 0.0
    assert client.models.request["config"].max_output_tokens == 128
    assert (
        client.models.request["config"].thinking_config.thinking_level
        == types.ThinkingLevel.LOW
    )


def test_gemini_generator_rejects_answer_cut_off_by_token_limit():
    client = FakeClient()
    client.models.response = SimpleNamespace(
        text="An incomplete answer",
        candidates=[
            SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)
        ],
    )
    generator = GeminiAnswerGenerator(
        client=client,
        model_name="test-model",
        temperature=0.0,
        max_tokens=128,
    )

    with pytest.raises(AnswerGenerationError) as error:
        generator.generate("What happened?", ["The event happened yesterday."])

    assert str(error.value) == (
        "Gemini's answer was cut off at the output token limit. "
        "Increase generation.max_tokens and try again."
    )
