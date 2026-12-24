"""Секреты и параметры развёртывания. Используются также при запуске миграций."""

from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class DatabaseSettings(BaseSettings):
    """Реквизиты PostgreSQL. Пароль передаётся как значение, без ручной сборки URL."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True
    )
    postgres_user: str = "parser"
    postgres_password: SecretStr = Field(min_length=12)
    postgres_db: str = "parser"
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)

    @property
    def url(self) -> URL:
        """Вернуть параметры подключения для драйвера psycopg 3."""
        return URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


class Settings(DatabaseSettings):
    """Конфигурация API с одной учётной записью оператора истории."""

    model_storage: Path = Path("models")
    api_username: str = Field(default="admin", min_length=1, max_length=128)
    api_password: SecretStr = Field(min_length=12)
    jwt_secret: SecretStr = Field(min_length=32)
    jwt_ttl_minutes: int = Field(default=30, ge=1, le=1440)

    @model_validator(mode="after")
    def check_secrets(self) -> Self:
        """Отклонить пустые значения и повторное использование одного секрета."""
        values = {
            s.get_secret_value()
            for s in (self.api_password, self.jwt_secret, self.postgres_password)
        }
        if len(values) != 3 or any(not v.strip() for v in values):
            raise ValueError("Задайте три отдельных непустых секрета.")
        return self
