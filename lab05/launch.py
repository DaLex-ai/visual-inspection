"""Start the local inspection screen and its CPU worker together."""

import argparse
import os
import signal
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
import webbrowser

from lab03.config import PROJECT


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def start(port, database, open_browser=False):
    environment = os.environ.copy()
    if database is not None:
        environment["INSPECTION_DB"] = str(database.resolve())
    url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    processes = []

    def spawn(*command):
        process = subprocess.Popen([sys.executable, *command], cwd=PROJECT, env=environment)
        processes.append(process)

    def check_processes():
        for process in processes:
            code = process.poll()
            if code is not None:
                raise SystemExit(f"Service subprocess exited with code {code}.")

    with TemporaryDirectory(prefix="inspection-ready-") as temporary:
        ready = Path(temporary) / "worker.ready"
        try:
            spawn("-m", "uvicorn", "visual_inspection.api:app", "--host", "127.0.0.1", "--port", str(port))
            spawn("-m", "visual_inspection.worker", "--ready-file", str(ready))
            deadline = monotonic() + 300
            while monotonic() < deadline:
                check_processes()
                if ready.is_file():
                    try:
                        with opener.open(url + "/api/v1/health", timeout=1) as response:
                            if response.status == 200:
                                break
                    except (URLError, TimeoutError):
                        pass
                sleep(0.20)
            else:
                raise SystemExit("Timed out waiting for the API and CPU worker.")
            print(f"Inspection ready: {url}", flush=True)
            if open_browser:
                webbrowser.open(url)
            while True:
                check_processes()
                sleep(0.30)
        except KeyboardInterrupt:
            return
        finally:
            for process in reversed(processes):
                stop(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--open", action="store_true", help="Open the local UI in a browser.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port requires a value between 1 and 65535.")

    def request_stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, request_stop)
    start(args.port, args.db, args.open)


if __name__ == "__main__":
    main()
