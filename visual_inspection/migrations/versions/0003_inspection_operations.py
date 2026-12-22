"""Persist product recipes, operator feedback and credential state."""

from alembic import op
import sqlalchemy as sa

revision = "0003_inspection_operations"
down_revision = "0002_ownership"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("batches", sa.Column("product_id", sa.Text(), nullable=True))
    op.add_column("jobs", sa.Column("image_sha256", sa.Text(), nullable=True))
    op.create_index("batches_owner_time", "batches", ["owner", "created_at", "id"])
    op.create_table(
        "inspection_feedback",
        sa.Column("job_id", sa.Text(), sa.ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("verdict", sa.Text(), nullable=False),
        sa.Column("note", sa.Text(), nullable=False),
        sa.Column("updated_at", sa.Float(), nullable=False),
        sa.CheckConstraint("verdict IN ('pass','defect','retake')"),
    )
    op.create_table(
        "inspection_credentials",
        sa.Column("owner", sa.Text(), primary_key=True),
        sa.Column("digest", sa.Text(), nullable=False),
        sa.Column("operator", sa.Boolean(), nullable=False),
        sa.Column("revoked", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade():
    db = op.get_bind()
    for table in ("inspection_feedback", "inspection_credentials"):
        if db.execute(sa.text(f"SELECT count(*) FROM {table}")).scalar():
            raise RuntimeError("Downgrade would discard inspection operations data.")
    if db.execute(sa.text("SELECT count(*) FROM batches WHERE product_id IS NOT NULL")).scalar():
        raise RuntimeError("Downgrade would discard product IDs.")
    op.drop_table("inspection_credentials")
    op.drop_table("inspection_feedback")
    op.drop_index("batches_owner_time", table_name="batches")
    op.drop_column("batches", "product_id")
    op.drop_column("jobs", "image_sha256")
