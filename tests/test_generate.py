from types import SimpleNamespace

from src.rrv.generate import GeminiAnswerGenerator


class FakeModels:
    def __init__(self):
        self.request = None

    def generate_content(self, *, model, contents, config):
        self.request = {
            "model": model,
            "contents": contents,
            "config": config,
        }
        return SimpleNamespace(text="  Answer from evidence.  ")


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
    assert client.models.request["config"].temperature == 0.0
    assert client.models.request["config"].max_output_tokens == 128
