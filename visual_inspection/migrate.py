"""Serialize and apply schema revisions to SQLite or PostgreSQL."""

import asyncio
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import create_async_engine

from .config import Settings


def apply(connection, target="head", *, downgrade=False):
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).with_name("migrations")))
    config.attributes["connection"] = connection
    (command.downgrade if downgrade else command.upgrade)(config, target)


def sqlite_migrate(path, target="head", *, downgrade=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite", database=str(path)))
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            apply(connection, target, downgrade=downgrade)
            connection.commit()
    finally:
        engine.dispose()


async def postgres_migrate(dsn, target="head", *, downgrade=False):
    engine = create_async_engine(
        make_url(dsn).set(drivername="postgresql+asyncpg"), connect_args={"timeout": 3, "command_timeout": 10}
    )
    try:
        async with engine.begin() as connection:
            await connection.execute(text("SELECT pg_advisory_xact_lock(92471053)"))
            await connection.run_sync(lambda conn: apply(conn, target, downgrade=downgrade))
    finally:
        await engine.dispose()


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=["upgrade", "downgrade"], default="upgrade", nargs="?")
    parser.add_argument("target", default="head", nargs="?")
    args = parser.parse_args()
    settings = Settings.from_environment()
    options = {"downgrade": args.direction == "downgrade"}
    if settings.dsn:
        asyncio.run(postgres_migrate(settings.dsn, args.target, **options))
    else:
        sqlite_migrate(settings.database, args.target, **options)


if __name__ == "__main__":
    main()
