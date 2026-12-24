"""Настройка Alembic через те же параметры PostgreSQL, что и у API."""

from alembic import context
from sqlalchemy import create_engine, pool

from ambiguity_parser.api.config import DatabaseSettings
from ambiguity_parser.api.database import Base


def migrate() -> None:
    """Поддержать вывод SQL без подключения и применение в одной транзакции."""
    url = DatabaseSettings().url
    if context.is_offline_mode():
        context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return
    engine = create_engine(url, poolclass=pool.NullPool, connect_args={"connect_timeout": 5})
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()


migrate()
