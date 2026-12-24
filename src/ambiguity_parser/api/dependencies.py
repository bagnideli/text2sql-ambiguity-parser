"""Зависимости маршрутов. Сессии живут только в рамках одного запроса."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from ambiguity_parser.inference.runtime import Registry

from .config import Settings
from .errors import unauthorized
from .security import valid_token


def get_settings(request: Request) -> Settings:
    """Взять конфигурацию текущего экземпляра приложения."""
    return request.app.state.settings


def get_registry(request: Request) -> Registry:
    """Вернуть общий реестр, не загружая модели."""
    return request.app.state.registry


def get_session(request: Request) -> Iterator[Session]:
    """Закрыть сессию и откатить незавершённую транзакцию при выходе."""
    with Session(request.app.state.engine) as session:
        yield session


Config = Annotated[Settings, Depends(get_settings)]
Models = Annotated[Registry, Depends(get_registry)]
Database = Annotated[Session, Depends(get_session)]
bearer = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)


def require_operator(settings: Config, token: Annotated[str | None, Depends(bearer)]) -> None:
    """Допускать только оператора с действующим JWT."""
    if not token or not valid_token(settings, token):
        raise unauthorized()
