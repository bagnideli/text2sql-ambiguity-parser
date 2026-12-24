"""Служебное хранилище метаданных. Таблицу создаёт Alembic."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import DateTime, String, delete, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    """Метаданные служебной схемы для Alembic."""


class Call(Base):
    """Одно обращение к известной модели. Время ответа включает ожидание и загрузку."""

    __tablename__ = "prediction_calls"

    request_id: Mapped[UUID] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    model_id: Mapped[str] = mapped_column(String(64), index=True)
    model_version: Mapped[str] = mapped_column(String(32))
    status_code: Mapped[int]
    error_code: Mapped[str | None] = mapped_column(String(64))
    response_ms: Mapped[float]
    inference_ms: Mapped[float | None]
    findings_count: Mapped[int | None]


def record(session: Session, call: Call) -> None:
    """Записать ровно один результат завершённого вызова."""
    with session.begin():
        session.add(call)


def check_ready(session: Session) -> None:
    """Проверить подключение и доступность всех колонок без чтения истории."""
    session.execute(select(Call).limit(0))


def history_page(
    session: Session, model: str | None, limit: int, offset: int
) -> tuple[int, list[Call]]:
    """Ограничить выдачу на стороне БД и стабилизировать порядок равных времён."""
    rows = select(Call)
    count = select(func.count()).select_from(Call)
    if model is not None:
        rows = rows.where(Call.model_id == model)
        count = count.where(Call.model_id == model)
    page = rows.order_by(Call.created_at.desc(), Call.request_id.desc()).offset(offset).limit(limit)
    return session.execute(count).scalar_one(), list(session.scalars(page))


def clear(session: Session) -> int:
    """Удалить только историю предсказаний одной транзакцией."""
    with session.begin():
        return session.connection().execute(delete(Call)).rowcount


def aggregate(
    session: Session,
) -> tuple[int, int, float | None, float | None, float | None, float | None, float | None]:
    """Рассчитать квантили с линейной интерполяцией в PostgreSQL за один запрос."""
    statement = select(
        func.count(Call.request_id),
        func.count(Call.request_id).filter(Call.status_code == 200),
        func.avg(Call.response_ms),
        *(func.percentile_cont(p).within_group(Call.response_ms) for p in (0.50, 0.90, 0.95, 0.99)),
    )
    total, success, mean, p50, p90, p95, p99 = session.execute(statement).one()
    return total, success, mean, p50, p90, p95, p99
