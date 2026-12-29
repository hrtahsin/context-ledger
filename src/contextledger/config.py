"""Connection settings for the existing Compose service."""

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
