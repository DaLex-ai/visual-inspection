"""Persist client ownership and trace propagation on submission."""

from alembic import op
import sqlalchemy as sa

revision = "0002_ownership"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("batches", sa.Column("owner", sa.Text(), nullable=False, server_default="__local__"))
    op.add_column("batches", sa.Column("traceparent", sa.Text(), nullable=True))
    op.create_index("batches_owner", "batches", ["owner"])


def downgrade():
    if op.get_bind().execute(sa.text("SELECT count(*) FROM batches WHERE owner <> '__local__'")).scalar():
        raise RuntimeError("Downgrade would remove access boundaries for existing data.")
    op.drop_index("batches_owner", table_name="batches")
    op.drop_column("batches", "traceparent")
    op.drop_column("batches", "owner")
