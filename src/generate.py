import os
from pathlib import Path
from typing import Any, Protocol

import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types


class GenerationConfigurationError(RuntimeError):
    pass


class AnswerGenerationError(RuntimeError):
    pass


class GenerateResponse(Protocol):
    text: str | None
    candidates: list["GenerateCandidate"] | None


class GenerateCandidate(Protocol):
    finish_reason: types.FinishReason | str | None


class GeminiModels(Protocol):
    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> GenerateResponse: ...


class GeminiClient(Protocol):
    models: GeminiModels


class GeminiAnswerGenerator:
    def __init__(
        self,
        client: GeminiClient,
        model_name: str,
        temperature: float,
        max_tokens: int,
        thinking_level: types.ThinkingLevel = types.ThinkingLevel.LOW,
    ) -> None:
        self.client = client
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.thinking_level = thinking_level

    def generate(self, question: str, evidence: list[str]) -> str:
        if not question.strip():
            raise ValueError("Question must not be empty.")
        if not evidence:
            raise ValueError("At least one evidence passage is required.")

        passages = "\n\n".join(
            f"[{index}] {text}" for index, text in enumerate(evidence, start=1)
        )
        prompt = (
            "Give a concise, complete answer in plain text, proportionate to "
            "the question. For broad requests such as 'tell me about X', give "
            "a brief overview of the main points, usually in 2-4 sentences, "
            "rather than listing every source statement. Combine closely related "
            "requirements, remove duplicate points and repeated openings, and "
            "paraphrase instead of copying each passage. Keep unrelated claims "
            "separate and each sentence easy to verify; give more detail when "
            "the question asks for it. Answer using only the supplied document "
            "evidence. Preserve the source's meaning, scope, qualifiers, degree "
            "of certainty, and responsible actor. Preserve normative wording "
            "such as shall, should, and may; do not turn notes or examples into "
            "requirements. If the evidence does not establish a requested "
            "detail, say so instead of guessing. The evidence may cover only "
            "part of the document, so do not imply this is a complete document "
            "summary unless it is supported by the supplied passages. Finish "
            "every thought and do not stop mid-sentence.\n\n"
            f"Question:\n{question.strip()}\n\n"
            f"Document evidence:\n{passages}"
        )

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                    thinking_config=types.ThinkingConfig(
                        thinking_level=self.thinking_level
                    ),
                ),
            )
        except errors.APIError as error:
            raise AnswerGenerationError(
                f"Gemini could not generate an answer: {error}"
            ) from error

        if (
            response.candidates
            and response.candidates[0].finish_reason
            in {types.FinishReason.MAX_TOKENS, "MAX_TOKENS"}
        ):
            raise AnswerGenerationError(
                "Gemini's answer was cut off at the output token limit. "
                "Increase generation.max_tokens and try again."
            )

        answer = response.text
        if not answer or not answer.strip():
            raise AnswerGenerationError("Gemini returned an empty answer.")
        return answer.strip()


def load_answer_generator() -> GeminiAnswerGenerator:
    project_root = Path(__file__).resolve().parents[1]
    with (project_root / "configs" / "default.yaml").open(
        encoding="utf-8"
    ) as file:
        config: dict[str, Any] = yaml.safe_load(file)

    generation = config["generation"]
    if generation["provider"] != "gemini":
        raise GenerationConfigurationError(
            f"Unsupported answer generation provider: {generation['provider']!r}."
        )

    load_dotenv(project_root / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise GenerationConfigurationError(
            "GEMINI_API_KEY is not set. Add it to the project .env file."
        )

    return GeminiAnswerGenerator(
        client=genai.Client(api_key=api_key),
        model_name=str(generation["model"]),
        temperature=float(generation["temperature"]),
        max_tokens=int(generation["max_tokens"]),
        thinking_level=types.ThinkingLevel(
            str(generation["thinking_level"]).upper()
        ),
    )
