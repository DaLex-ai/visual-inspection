"""Rotate/revoke seeded accounts without restarting API processes."""

import argparse
import asyncio
from hashlib import sha256
import secrets

from .backend import make_backend
from .config import Settings


async def change(settings, owner, action):
    if not settings.credentials:
        raise ValueError("Configure authenticated mode and seed accounts first.")
    store = make_backend(settings)
    await store.open()
    try:
        token = secrets.token_urlsafe(32) if action == "rotate" else None
        digest = sha256(token.encode()).hexdigest() if token else None
        if not await store.change_credential(owner, digest):
            raise ValueError("Unknown account.")
        return token
    finally:
        await store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["rotate", "revoke"])
    parser.add_argument("owner")
    args = parser.parse_args()
    token = asyncio.run(change(Settings.from_environment(), args.owner, args.action))
    print("New token (shown once): " + token if token else "Account revoked.")


if __name__ == "__main__":
    main()
