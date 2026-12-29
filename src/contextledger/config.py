"""Validated configuration read once at application startup."""

import os
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class DatabaseSettings(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    host: str = Field(alias="POSTGRES_HOST", min_length=1)
    port: int = Field(alias="POSTGRES_PORT", ge=1, le=65535)
    dbname: str = Field(alias="POSTGRES_DB", min_length=1)
    user: str = Field(alias="POSTGRES_USER", min_length=1, repr=False)
    password: SecretStr = Field(alias="POSTGRES_PASSWORD", min_length=1)

    @classmethod
    def from_env(cls) -> Self:
        return cls.model_validate(os.environ)


class OpenAISettings(BaseModel):
    model_config = ConfigDict(
        frozen=True, hide_input_in_errors=True, str_strip_whitespace=True
    )

    api_key: SecretStr = Field(alias="OPENAI_API_KEY", min_length=1, repr=False)
    model: str = Field(default="gpt-6-luna", alias="OPENAI_MODEL", min_length=1)
    timeout_seconds: float = Field(
        default=30, alias="OPENAI_TIMEOUT_SECONDS", gt=0, le=120
    )
    max_output_tokens: int = Field(
        default=1024, alias="OPENAI_MAX_OUTPUT_TOKENS", ge=16, le=4096
    )
    max_retries: int = Field(default=0, alias="OPENAI_MAX_RETRIES", ge=0, le=2)

    @classmethod
    def from_env(cls) -> Self | None:
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            return None
        return cls.model_validate(os.environ)
