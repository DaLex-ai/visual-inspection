"""Adopt existing databases without rebuilding their tables."""

from alembic import op
from visual_inspection.queue import SCHEMA

revision = "0001_baseline"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    schema = SCHEMA
    if op.get_bind().dialect.name == "postgresql":
        schema = (
            schema.replace("id INTEGER PRIMARY KEY", "id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY")
            .replace(" REAL", " DOUBLE PRECISION")
            .replace(" BLOB", " BYTEA")
        )
    for statement in schema.split(";"):
        if statement.strip():
            op.execute(statement)


def downgrade():
    raise RuntimeError("The baseline may contain pre-existing inspection data; restore from backup.")
