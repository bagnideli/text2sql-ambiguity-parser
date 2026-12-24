"""Однократная локальная подготовка настроек Compose без вывода секретов."""

import os
import secrets
from pathlib import Path


def main() -> None:
    """Заполнить пустые секреты из шаблона и отказаться от перезаписи существующего .env."""
    root = Path(__file__).resolve().parents[1]
    content = (root / ".env.example").read_text(encoding="utf-8")
    for name in ("POSTGRES_PASSWORD", "API_PASSWORD", "JWT_SECRET"):
        content = content.replace(f"{name}=\n", f"{name}={secrets.token_urlsafe(36)}\n")
    try:
        fd = os.open(root / ".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise SystemExit("Файл .env уже существует. Настройки сохранены без изменений.") from None
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
        out.write(content)
    print("Файл .env подготовлен. Храните его локально.")


if __name__ == "__main__":
    main()
