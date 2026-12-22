"""Storage selection shared by the API, worker and release CLI."""

import asyncio
import sqlite3

import asyncpg
from sqlalchemy.exc import SQLAlchemyError

from visual_inspection.queue import Store
from lab04.releases import Registry
from visual_inspection.postgres import PostgresStore

DATABASE_ERRORS = (
    OSError,
    TimeoutError,
    asyncpg.PostgresError,
    asyncpg.InterfaceError,
    sqlite3.Error,
    SQLAlchemyError,
)


class SQLiteBackend:
    def __init__(self, settings):
        self.store = Store(settings)
        self.registry = Registry(self.store)
        self.settings = settings

    async def open(self):
        await asyncio.to_thread(self.store.initialize)
        await asyncio.to_thread(self.registry.initialize)

    async def close(self):
        pass

    async def probe(self):
        def query():
            from contextlib import closing

            with closing(self.store.connect()) as db:
                return db.execute("SELECT sqlite_version()").fetchone()[0]

        return await asyncio.to_thread(query)

    async def active(self):
        return await asyncio.to_thread(self.registry.active)

    async def snapshot(self):
        return await asyncio.to_thread(self.registry.snapshot)

    async def switch(self, recipe, version=None):
        return await asyncio.to_thread(self.registry.switch, recipe, version)

    def __getattr__(self, name):
        if name not in {
            "submit",
            "claim",
            "renew",
            "finish",
            "counts",
            "get_job",
            "get_batch",
            "history",
            "feedback",
            "credential",
            "change_credential",
        }:
            raise AttributeError(name)

        async def call(*args, **kwargs):
            return await asyncio.to_thread(getattr(self.store, name), *args, **kwargs)

        return call


def make_backend(settings):
    return PostgresStore(settings) if settings.dsn else SQLiteBackend(settings)
