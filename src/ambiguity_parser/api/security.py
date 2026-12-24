"""JWT с фиксированными алгоритмом, издателем и аудиторией для оператора истории."""

import hmac
from datetime import UTC, datetime, timedelta

import jwt

from .config import Settings
from .schemas import Token

ISSUER = "ambiguity-parser"
AUDIENCE = "prediction-history"


def issue_token(settings: Settings, username: str, password: str) -> Token | None:
    """Сравнить обе части учётных данных и выдать JWT с ограниченным сроком действия."""
    login_ok = hmac.compare_digest(username.encode(), settings.api_username.encode())
    password_ok = hmac.compare_digest(
        password.encode(), settings.api_password.get_secret_value().encode()
    )
    if not login_ok or not password_ok:
        return None
    now = datetime.now(UTC)
    lifetime = timedelta(minutes=settings.jwt_ttl_minutes)
    token = jwt.encode(
        {
            "sub": settings.api_username,
            "iss": ISSUER,
            "aud": AUDIENCE,
            "iat": now,
            "exp": now + lifetime,
        },
        settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    return Token(access_token=token, expires_in=int(lifetime.total_seconds()))


def valid_token(settings: Settings, token: str) -> bool:
    """Проверить подпись, срок, получателя и актуальную учётную запись."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            issuer=ISSUER,
            audience=AUDIENCE,
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        )
    except jwt.InvalidTokenError:
        return False
    return payload["sub"] == settings.api_username
