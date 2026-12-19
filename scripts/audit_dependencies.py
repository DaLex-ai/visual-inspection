"""Audit all pinned runtime packages, mapping PyTorch CPU wheels to public release versions."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("local-reports/vi-dependency-audit.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "requirements.txt"
        subprocess.run(
            [
                "uv",
                "export",
                "--locked",
                "--no-default-groups",
                "--group",
                "web",
                "--group",
                "ml",
                "--group",
                "tracking",
                "--no-hashes",
                "--no-emit-project",
                "-o",
                str(path),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"(?m)^(torch(?:vision)?==[^\s;]+)\+cpu(?=\s|;|$)", r"\1", text)
        path.write_text(text, encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--disable-pip",
                "--no-deps",
                "-r",
                str(path),
                "--format",
                "json",
                "-o",
                str(args.output),
            ]
        )
    report = json.loads(args.output.read_text(encoding="utf-8"))
    skipped = [row["name"] for row in report["dependencies"] if "skip_reason" in row]
    print("Dependency entries:", len(report["dependencies"]), "skipped:", skipped)
    if skipped or result.returncode:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
