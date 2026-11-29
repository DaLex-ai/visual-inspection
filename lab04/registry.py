"""Manage the active model from a local operator terminal."""

import argparse
import asyncio
import json

from lab03.config import RECIPES, Settings
from visual_inspection.backend import make_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    promote = commands.add_parser("promote")
    promote.add_argument("recipe", choices=RECIPES)
    promote.add_argument("version")
    rollback = commands.add_parser("rollback")
    rollback.add_argument("recipe", choices=RECIPES)
    args = parser.parse_args()

    try:
        asyncio.run(execute(args))
    except ValueError as exc:
        parser.error(str(exc))


async def execute(args):
    store = make_backend(Settings.from_environment())
    await store.open()
    try:
        if args.command == "promote":
            await store.switch(args.recipe, args.version)
        elif args.command == "rollback":
            await store.switch(args.recipe)
        print(json.dumps(await store.snapshot(), indent=2))
    finally:
        await store.close()


if __name__ == "__main__":
    main()
