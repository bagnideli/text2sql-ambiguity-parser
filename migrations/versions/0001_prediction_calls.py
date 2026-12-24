"""История обращений к моделям без сохранения входа и ответа."""

import sqlalchemy as sa
from alembic import op

revision = "0001_prediction_calls"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Создать таблицу истории и индексы для выдачи по времени и модели."""
    op.create_table(
        "prediction_calls",
        sa.Column("request_id", sa.Uuid(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_id", sa.String(64), nullable=False),
        sa.Column("model_version", sa.String(32), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=False),
        sa.Column("error_code", sa.String(64)),
        sa.Column("response_ms", sa.Float(), nullable=False),
        sa.Column("inference_ms", sa.Float()),
        sa.Column("findings_count", sa.Integer()),
    )
    for name in ("created_at", "model_id"):
        op.create_index(f"ix_prediction_calls_{name}", "prediction_calls", [name])


def downgrade() -> None:
    """Удалить служебную историю и оба индекса."""
    op.drop_table("prediction_calls")
