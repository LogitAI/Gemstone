"""Korean IME check of the web (Wasm) client in Chromium, run by hand (#41).

Serves a built web bundle, focuses the chat input, types ``abc`` and then composes Korean through
Chrome DevTools' IME input (``Input.imeSetComposition`` and ``Input.insertText``, the events a
Korean 2-set IME sends), and reads the field back through the clipboard. Two cases:

1. ``abc`` + ``ㅎ ㅏ ㄴ ㄱ ㅡ ㄹ``: expected ``abc한글`` (CMP-8607 / CMP-8751 removed or replaced the
   character before the caret).
2. Then two Left arrows and ``ㄷ ㅏ``: expected ``abc다한글`` (the composition lands at the caret,
   not where it started).

It covers Chromium only. Firefox (CMP-8872) and Safari, and a real OS IME, stay a check by hand.
Not run in CI (team leader, 2026-12-11). Playwright comes from uv's cache, not from the project,
and its browser lives in this repository's ``.cache/ms-playwright``:

    PLAYWRIGHT_BROWSERS_PATH=.cache/ms-playwright uv run --no-project --with playwright \\
        python -m playwright install chromium
    PLAYWRIGHT_BROWSERS_PATH=.cache/ms-playwright uv run --no-project --with playwright \\
        python tools/web_ime_check.py [bundle_dir] [--click X,Y] [--screenshot PNG]

``bundle_dir`` defaults to ``api/src/main/webpack``; the ``web-bundle`` artifact of a ``test.yml``
run (``gh run download <id> -n web-bundle -D <dir>``) is the bundle of that commit. Exit status 0
when both cases match, 1 when one does not.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
VIEWPORT = {"width": 1200, "height": 800}
# The chat input of the current client at that viewport ("Ask default anything...").
DEFAULT_CLICK = (740, 761)


class _Handler(http.server.SimpleHTTPRequestHandler):
    """Static files with the cross-origin isolation headers the bundle's ``_headers`` asks for."""

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args) -> None:
        pass


def _serve(directory: pathlib.Path) -> http.server.ThreadingHTTPServer:
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(_Handler, directory=str(directory))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _field_text(page) -> str:
    page.keyboard.press("ControlOrMeta+a")
    page.keyboard.press("ControlOrMeta+c")
    time.sleep(0.3)
    text = page.evaluate("() => navigator.clipboard.readText()")
    page.keyboard.press("End")
    time.sleep(0.3)
    return text


def run(bundle: pathlib.Path, click: tuple[int, int], screenshot: pathlib.Path | None) -> int:
    from playwright.sync_api import sync_playwright

    server = _serve(bundle)
    origin = f"http://127.0.0.1:{server.server_address[1]}"
    failures = 0
    try:
        with sync_playwright() as p:
            # Full Chromium with SwiftShader: the headless shell never finishes a frame of Skiko's WebGL canvas.
            browser = p.chromium.launch(
                channel="chromium", args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
            )
            context = browser.new_context(viewport=VIEWPORT)
            context.grant_permissions(["clipboard-read", "clipboard-write"], origin=origin)
            page = context.new_page()
            page.goto(f"{origin}/index.html")
            time.sleep(6)  # Wasm start-up; the canvas has no DOM to wait on.
            page.mouse.click(*click)
            time.sleep(0.5)
            cdp = context.new_cdp_session(page)

            # A real IME sends a "Process" key (keyCode 229) around every composition step. Without it the
            # Compose 1.8.1 bundle passes; with it that bundle turns abc + 한글 into "ab글" (CMP-8607).
            process = {"windowsVirtualKeyCode": 229, "key": "Process", "code": "KeyG"}

            def compose(*steps: str) -> None:
                for text in steps:
                    cdp.send("Input.dispatchKeyEvent", {"type": "rawKeyDown", **process})
                    time.sleep(0.05)
                    cdp.send(
                        "Input.imeSetComposition",
                        {"text": text, "selectionStart": len(text), "selectionEnd": len(text)},
                    )
                    time.sleep(0.15)
                    cdp.send("Input.dispatchKeyEvent", {"type": "keyUp", **process})
                cdp.send("Input.insertText", {"text": steps[-1]})
                time.sleep(0.15)

            # Keys at a typist's pace: sent back to back, Compose has not applied one key when the next
            # arrives, and an arrow press is lost (the composition then lands at the end of the text).
            page.keyboard.type("abc", delay=80)
            time.sleep(0.5)
            compose("ㅎ", "하", "한")
            compose("ㄱ", "그", "글")
            time.sleep(0.3)
            first = _field_text(page)
            print(f"1. abc + 한글: {json.dumps(first, ensure_ascii=False)} (expected \"abc한글\")")
            failures += first != "abc한글"

            for _ in range(2):
                page.keyboard.press("ArrowLeft")
                time.sleep(0.3)
            compose("ㄷ", "다")
            time.sleep(0.3)
            if screenshot:
                page.screenshot(path=str(screenshot))
            second = _field_text(page)
            print(f"2. caret moved, 다: {json.dumps(second, ensure_ascii=False)} (expected \"abc다한글\")")
            failures += second != "abc다한글"
            print(f"Chromium {browser.version}, bundle {bundle}")
            browser.close()
    finally:
        server.shutdown()
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", nargs="?", default=str(ROOT / "api" / "src" / "main" / "webpack"))
    parser.add_argument("--click", default=",".join(map(str, DEFAULT_CLICK)), help="X,Y of the text field")
    parser.add_argument("--screenshot", type=pathlib.Path)
    args = parser.parse_args(argv)
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".cache" / "ms-playwright"))
    x, y = (int(v) for v in args.click.split(","))
    return run(pathlib.Path(args.bundle).resolve(), (x, y), args.screenshot)


if __name__ == "__main__":
    sys.exit(main())
