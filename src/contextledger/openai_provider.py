"""Synchronous OpenAI Responses adapter for the answer service."""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from json import JSONDecodeError

from openai import APIResponseValidationError, OpenAI, OpenAIError
from openai.types.responses import ResponseUsage
from pydantic import ValidationError

from .config import OpenAISettings
from .contracts import GeneratedAnswer
from .grounding import GroundedDraft
from .llm import GenerationUnavailable, InvalidGeneration
from .prompts import ANSWER_INSTRUCTIONS, answer_input
from .search import SearchHit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpenAIProvider:
    client: OpenAI
    model: str
    max_output_tokens: int

    def generate(
        self, *, query: str, evidence: tuple[SearchHit, ...]
    ) -> GeneratedAnswer:
        payload = answer_input(query, evidence)
        try:
            response = self.client.responses.parse(
                model=self.model,
                instructions=ANSWER_INSTRUCTIONS,
                input=payload,
                text_format=GroundedDraft,
                reasoning={"effort": "low"},
                max_output_tokens=self.max_output_tokens,
                store=False,
            )
        except (ValidationError, JSONDecodeError, APIResponseValidationError):
            raise InvalidGeneration from None
        except (AttributeError, TypeError):
            # The SDK's parser assumes a JSON object with iterable output even
            # when a gateway sends plain text or a malformed envelope with 200.
            raise InvalidGeneration from None
        except OpenAIError as exc:
            # SDK exceptions may contain the request, credentials or response body.
            logger.warning("OpenAI request failed (%s)", type(exc).__name__)
            raise GenerationUnavailable from None

        # Treat optional usage metadata as untrusted. Log only numeric counts.
        match response.usage:
            case ResponseUsage(input_tokens=int(inputs), output_tokens=int(outputs)):
                logger.info(
                    "OpenAI usage input_tokens=%d output_tokens=%d", inputs, outputs
                )
        if response.error is not None or response.status == "failed":
            raise GenerationUnavailable
        # Refusals have no parsed answer. A truncated response may still parse.
        draft = response.output_parsed
        if response.status != "completed" or draft is None:
            raise InvalidGeneration
        return draft.verify(evidence)


@contextmanager
def openai_provider_from_env() -> Generator[OpenAIProvider | None, None, None]:
    """Own one client and connection pool for the application lifespan."""
    settings = OpenAISettings.from_env()
    if settings is None:
        yield None
        return

    with OpenAI(
        api_key=settings.api_key.get_secret_value().strip(),
        timeout=settings.timeout_seconds,
        max_retries=settings.max_retries,
    ) as client:
        yield OpenAIProvider(client, settings.model, settings.max_output_tokens)
