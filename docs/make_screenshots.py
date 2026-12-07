"""Capture dashboard screenshots with headless Microsoft Edge over the DevTools protocol.

Usage (API on :8000 and dashboard on :8501 must be running):
    python docs/make_screenshots.py

Streamlit renders over a websocket, so a plain `--screenshot` captures an empty page; this script
navigates, waits in real time for the page to settle, then captures. Uses only httpx and websockets,
which are already dependencies.
"""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import websockets

EDGE_CANDIDATES = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)
DASHBOARD = "http://127.0.0.1:8501"
OUT = Path(__file__).resolve().parent / "screenshots"
PORT = 9333


async def capture(ws_url: str, url: str, path: Path, wait_s: float, height: int) -> None:
    async with websockets.connect(ws_url, max_size=50_000_000) as ws:
        counter = 0

        async def send(method: str, params: dict | None = None) -> dict:
            nonlocal counter
            counter += 1
            await ws.send(json.dumps({"id": counter, "method": method, "params": params or {}}))
            while True:
                message = json.loads(await ws.recv())
                if message.get("id") == counter:
                    return message.get("result", {})

        await send("Emulation.setDeviceMetricsOverride", {"width": 1500, "height": height, "deviceScaleFactor": 1, "mobile": False})
        await send("Page.navigate", {"url": url})
        await asyncio.sleep(wait_s)
        shot = await send("Page.captureScreenshot", {"format": "png"})
        path.write_bytes(base64.b64decode(shot["data"]))


def main(pages: list[tuple[str, str, float, int]]) -> None:
    edge = next((p for p in EDGE_CANDIDATES if Path(p).exists()), None)
    if edge is None:
        sys.exit("Microsoft Edge not found")
    OUT.mkdir(parents=True, exist_ok=True)
    profile = tempfile.mkdtemp(prefix="fixmate-edge-")
    browser = subprocess.Popen(
        [edge, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--remote-debugging-port={PORT}",
         f"--user-data-dir={profile}", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        targets: list[dict] = []
        while time.monotonic() < deadline:
            try:
                targets = [t for t in httpx.get(f"http://127.0.0.1:{PORT}/json").json() if t.get("type") == "page"]
                if targets:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        if not targets:
            sys.exit("could not attach to Edge")
        for name, query, wait_s, height in pages:
            path = OUT / f"{name}.png"
            asyncio.run(capture(targets[0]["webSocketDebuggerUrl"], f"{DASHBOARD}/{query}", path, wait_s, height))
            print(f"{path} ({path.stat().st_size} bytes)")
    finally:
        browser.kill()


if __name__ == "__main__":
    requested = sys.argv[1:]
    default = [
        ("diagnose", "?page=Diagnose", 15, 1000),
        ("cases", "?page=Cases", 20, 1800),
        ("benchmark", "?page=Benchmark", 25, 2600),
        ("repair-runs", "?page=Repair+runs", 20, 2400),
        ("repositories", "?page=Repositories", 15, 900),
    ]
    main([p for p in default if not requested or p[0] in requested])
