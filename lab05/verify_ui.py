"""Verify the upload, live inference and result overlays in Chromium."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from playwright.sync_api import expect, sync_playwright

from lab03.config import PROJECT
from lab05.launch import stop


def check(output, screenshot, chromium=None):
    with TemporaryDirectory(prefix="inspection-browser-") as temporary:
        work = Path(temporary)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        with (work / "services.log").open("w+", encoding="utf-8") as logs:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "lab05.launch",
                    "--port",
                    str(port),
                    "--db",
                    str(work / "checks.sqlite3"),
                ],
                cwd=PROJECT,
                env=os.environ.copy(),
                stdout=logs,
                stderr=logs,
            )
            try:
                log_path = work / "services.log"
                deadline = monotonic() + 60
                while monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("Launcher terminated before the browser check.")
                    if "Inspection ready:" in log_path.read_text(encoding="utf-8"):
                        break
                    sleep(0.15)
                else:
                    raise TimeoutError("Launcher did not become ready.")

                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(executable_path=chromium, headless=True)
                    page = browser.new_page(
                        base_url=f"http://127.0.0.1:{port}", viewport={"width": 1440, "height": 960}
                    )
                    errors = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.goto("/", wait_until="networkidle", timeout=20000)
                    run = page.get_by_role("button", name="Проверить снимок")
                    expect(run).to_be_enabled()
                    expect(page.locator("#preview-image")).to_be_visible()
                    run.click()
                    expect(page.locator("#report")).to_be_visible(timeout=20000)
                    expect(page.locator("#version")).to_contain_text("bottle-")
                    bottle = page.locator("#raw-link").get_attribute("href")
                    assert bottle is not None
                    bottle_result = page.request.get(bottle).json()
                    assert bottle_result["result"]["local_heatmap"]["width"] == 128

                    page.locator("#recipe").select_option("screw_bag")
                    expect(page.locator("#photo-label")).to_contain_text("синтетика")
                    # Exercise actual file upload after changing the model.
                    page.locator("#file").set_input_files(str(PROJECT / "lab03/examples/screw_bag.png"))
                    expect(page.locator("#photo-label")).to_have_text("screw_bag.png")
                    run.click()
                    expect(page.locator("#report")).to_be_visible(timeout=20000)
                    expect(page.locator("#counts tr")).to_have_count(4)
                    expect(page.locator("#history-list li")).to_have_count(2)
                    expect(page.locator("#version")).to_contain_text("screw_bag-")
                    route = page.locator("#raw-link").get_attribute("href")
                    assert route is not None
                    kit_result = page.request.get(route).json()
                    assert kit_result["result"]["local_heatmap"]["width"] == 224
                    visible_pixels = """() => {
                        const canvas = document.getElementById('evidence-layer');
                        return canvas.width > 1 && canvas.height > 1 &&
                          canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data
                            .some((v, i) => i % 4 === 3 && v > 0);
                    }"""
                    page.wait_for_function(visible_pixels)
                    page.locator("#heat-toggle").uncheck()
                    page.locator("#points-toggle").uncheck()
                    page.wait_for_function("() => !(" + visible_pixels + ")()")
                    page.locator("#heat-toggle").check()
                    page.locator("#points-toggle").check()
                    page.wait_for_function(visible_pixels)
                    screenshot.parent.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(screenshot), full_page=True)

                    page.set_viewport_size({"width": 390, "height": 844})
                    expect(page.locator("#report")).to_be_visible()
                    try:
                        page.wait_for_function(
                            "document.documentElement.scrollWidth <= window.innerWidth", timeout=3000
                        )
                    except Exception:
                        print(
                            page.evaluate("""() => ({
                            width: window.innerWidth, actual: document.documentElement.scrollWidth,
                            overflow: [...document.querySelectorAll('body *')].filter(element =>
                                element.getBoundingClientRect().right > window.innerWidth + 1)
                                .map(element => [element.tagName, element.className,
                                    Math.round(element.getBoundingClientRect().right)])
                        })"""),
                            file=sys.stderr,
                        )
                        raise
                    assert not errors, errors
                    browser.close()
            except Exception:
                logs.flush()
                print(log_path.read_text(encoding="utf-8"), file=sys.stderr)
                raise
            finally:
                stop(process)

    report = {
        "browser": "Chromium",
        "launch": "API and CPU worker",
        "checks": [
            "live inference for both recipes",
            "local PNG upload",
            "overlay enabled/disabled",
            "mobile layout without horizontal scrolling",
            "session history",
            "raw API result link",
        ],
        "versions": {"bottle": bottle_result["model_version"], "screw_bag": kit_result["model_version"]},
        "kit_reasons": [item["code"] for item in kit_result["result"]["reasons"]],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--screenshot", type=Path, required=True)
    parser.add_argument("--chromium", type=Path, help="Use a specific Chromium executable.")
    args = parser.parse_args()
    check(args.output, args.screenshot, args.chromium)


if __name__ == "__main__":
    main()
