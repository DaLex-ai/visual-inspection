"""Export owner-scoped feedback and image hashes, without retaining image bytes."""

import argparse
import asyncio
import json
from pathlib import Path

from visual_inspection.backend import make_backend
from visual_inspection.config import Settings


async def export(owner, output, settings=None):
    store = make_backend(settings or Settings.from_environment())
    await store.open()
    count = 0
    try:
        with output.open("x", encoding="utf-8") as file:
            offset = 0
            while rows := await store.history(owner, 100, offset):
                for row in rows:
                    if not row["feedback"]:
                        continue
                    feedback = await store.feedback(owner, row["id"])
                    if feedback and feedback.get("feedback"):
                        file.write(
                            json.dumps({**row, "review": feedback["feedback"]}, ensure_ascii=False) + "\n"
                        )
                        count += 1
                offset += len(rows)
    finally:
        await store.close()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("Exported", asyncio.run(export(args.owner, args.output)), "reviews")


if __name__ == "__main__":
    main()
