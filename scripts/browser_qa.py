#!/usr/bin/env python3
"""Run the checked replay matrix in installed Chromium through the DevTools protocol."""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlopen

VIEWPORTS = (
    (1440, 900, "pigou", "best_response", False, "0", "network", "shares"),
    (1280, 800, "braess", "hedge", True, "final", "cost", "shares"),
    (1024, 768, "parallel_links", "fictitious_play", False, "middle", "learning", "shares"),
    (768, 1024, "grid", "independent_q", True, "final", "network", "shares"),
    (390, 844, "pigou", "hedge", False, "middle", "learning", "deviation"),
)


def installed_chrome() -> str:
    """Return the first supported installed Chromium executable."""
    candidates = (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError("Chrome or Chromium was not found")


class DevToolsSocket:
    """Small dependency-free WebSocket client for Chrome DevTools Protocol."""

    def __init__(self, websocket_url: str) -> None:
        parsed = urlparse(websocket_url)
        if parsed.scheme != "ws" or not parsed.hostname or not parsed.port:
            raise ValueError(f"unsupported DevTools URL: {websocket_url}")
        self._socket = socket.create_connection((parsed.hostname, parsed.port), timeout=10)
        self._socket.settimeout(90)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            f"GET {parsed.path} HTTP/1.1\r\n"
            f"Host: {parsed.hostname}:{parsed.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "Origin: http://localhost\r\n\r\n"
        )
        self._socket.sendall(request.encode("ascii"))
        response = self._read_until(b"\r\n\r\n")
        if b" 101 " not in response.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"DevTools WebSocket upgrade failed: {response[:200]!r}")
        self._next_id = 1
        self.runtime_errors: list[str] = []

    def close(self) -> None:
        """Close the DevTools socket."""
        self._socket.close()

    def _read_until(self, marker: bytes) -> bytes:
        data = bytearray()
        while marker not in data:
            chunk = self._socket.recv(4096)
            if not chunk:
                raise RuntimeError("DevTools socket closed during handshake")
            data.extend(chunk)
        return bytes(data)

    def _read_exact(self, length: int) -> bytes:
        data = bytearray()
        while len(data) < length:
            chunk = self._socket.recv(length - len(data))
            if not chunk:
                raise RuntimeError("DevTools socket closed")
            data.extend(chunk)
        return bytes(data)

    def _send_frame(self, payload: bytes, opcode: int = 1) -> None:
        first = 0x80 | opcode
        length = len(payload)
        if length < 126:
            header = struct.pack("!BB", first, 0x80 | length)
        elif length < 65536:
            header = struct.pack("!BBH", first, 0x80 | 126, length)
        else:
            header = struct.pack("!BBQ", first, 0x80 | 127, length)
        mask = os.urandom(4)
        masked = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        self._socket.sendall(header + mask + masked)

    def _read_frame(self) -> tuple[bool, int, bytes]:
        first, second = struct.unpack("!BB", self._read_exact(2))
        finished = bool(first & 0x80)
        opcode = first & 0x0F
        masked = bool(second & 0x80)
        length = second & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._read_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._read_exact(8))[0]
        mask = self._read_exact(4) if masked else b""
        payload = self._read_exact(length)
        if masked:
            payload = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        return finished, opcode, payload

    def _read_message(self) -> dict[str, Any]:
        fragments = bytearray()
        while True:
            finished, opcode, payload = self._read_frame()
            if opcode == 8:
                raise RuntimeError("DevTools closed the WebSocket")
            if opcode == 9:
                self._send_frame(payload, opcode=10)
                continue
            if opcode not in {0, 1}:
                continue
            fragments.extend(payload)
            if finished:
                return json.loads(fragments.decode("utf-8"))

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send a CDP command and return its result."""
        message_id = self._next_id
        self._next_id += 1
        message: dict[str, Any] = {"id": message_id, "method": method}
        if params is not None:
            message["params"] = params
        self._send_frame(json.dumps(message, separators=(",", ":")).encode("utf-8"))
        while True:
            response = self._read_message()
            self._record_event(response)
            if response.get("id") != message_id:
                continue
            if "error" in response:
                raise RuntimeError(f"{method} failed: {response['error']}")
            return response.get("result", {})

    def _record_event(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        params = message.get("params", {})
        if method == "Runtime.exceptionThrown":
            detail = params.get("exceptionDetails", {})
            self.runtime_errors.append(str(detail.get("text", "runtime exception")))
        if method == "Log.entryAdded" and params.get("entry", {}).get("level") == "error":
            self.runtime_errors.append(str(params["entry"].get("text", "console error")))

    def evaluate(self, expression: str, *, await_promise: bool = False) -> Any:
        """Evaluate JavaScript and return its JSON-serializable value."""
        response = self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "awaitPromise": await_promise,
                "returnByValue": True,
                "userGesture": True,
            },
        )
        if "exceptionDetails" in response:
            raise RuntimeError(f"JavaScript evaluation failed: {response['exceptionDetails']}")
        return response.get("result", {}).get("value")


def wait_for_debug_port(profile: Path, process: subprocess.Popen[bytes]) -> int:
    """Wait for Chrome's selected remote-debugging port."""
    port_file = profile / "DevToolsActivePort"
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Chrome exited before DevTools was ready: {process.returncode}")
        if port_file.is_file():
            return int(port_file.read_text(encoding="utf-8").splitlines()[0])
        time.sleep(0.05)
    raise RuntimeError("Chrome DevTools port did not become ready")


def page_websocket_url(port: int) -> str:
    """Return the first page target's WebSocket URL."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as response:
                targets = json.load(response)
            pages = [target for target in targets if target.get("type") == "page"]
            if pages:
                return str(pages[0]["webSocketDebuggerUrl"])
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("Chrome page target did not become ready")


def set_viewport(devtools: DevToolsSocket, width: int, height: int) -> None:
    """Apply an exact CSS-pixel viewport, including widths below Chrome's window minimum."""
    devtools.call(
        "Emulation.setDeviceMetricsOverride",
        {
            "width": width,
            "height": height,
            "deviceScaleFactor": 1,
            "mobile": False,
            "screenWidth": width,
            "screenHeight": height,
        },
    )


def wait_for_site(devtools: DevToolsSocket, url: str, *, enhanced: bool = True) -> None:
    """Navigate and wait for either the enhanced or static site state."""
    devtools.call("Page.navigate", {"url": url})
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        expression = "document.readyState === 'complete'"
        if enhanced:
            expression += " && !document.querySelector('#network-control').disabled"
        try:
            if devtools.evaluate(expression):
                return
        except RuntimeError:
            pass
        time.sleep(0.05)
    raise RuntimeError(f"site did not reach the expected state: {url}")


def capture_png(devtools: DevToolsSocket, destination: Path) -> None:
    """Capture the current viewport as a PNG."""
    response = devtools.call(
        "Page.captureScreenshot",
        {"format": "png", "fromSurface": True, "captureBeyondViewport": False},
    )
    destination.write_bytes(base64.b64decode(response["data"]))


def page_checks(devtools: DevToolsSocket) -> dict[str, Any]:
    """Collect visual, math, focus, and contrast smoke checks for the visible state."""
    return dict(
        devtools.evaluate(
            """(() => {
              const style = getComputedStyle(document.documentElement);
              const rgb = value => {
                const probe = document.createElement('span');
                probe.style.color = value;
                document.body.append(probe);
                const parts = getComputedStyle(probe).color.match(/[\\d.]+/g).map(Number);
                probe.remove();
                return parts.slice(0, 3);
              };
              const lum = color => color.map(value => {
                const channel = value / 255;
                return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
              }).reduce((sum, value, index) => sum + value * [0.2126, 0.7152, 0.0722][index], 0);
              const ratio = (first, second) => {
                const values = [lum(rgb(first)), lum(rgb(second))].sort((a, b) => b - a);
                return (values[0] + 0.05) / (values[1] + 0.05);
              };
              const focusTarget = document.activeElement;
              const focusStyle = getComputedStyle(focusTarget);
              const adjacentIndicator = focusTarget.classList.contains('network-edge-hit')
                ? getComputedStyle(focusTarget.nextElementSibling).stroke
                : 'none';
              const visibleSvg = document.querySelector('.replay-panel:not([hidden]) svg');
              return {
                width: document.documentElement.clientWidth,
                height: window.innerHeight,
                overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
                katexCount: document.querySelectorAll('.katex').length,
                resultReady: document.querySelector('#results-status').classList.contains('ready'),
                visibleSvg: Boolean(visibleSvg && visibleSvg.getBoundingClientRect().width > 0),
                focusTarget: focusTarget.tagName.toLowerCase(),
                focusOutline: (focusStyle.outlineStyle !== 'none' && parseFloat(focusStyle.outlineWidth) >= 2)
                  || (adjacentIndicator !== 'none' && adjacentIndicator !== 'transparent'),
                textContrast: ratio(style.getPropertyValue('--text'), style.getPropertyValue('--background')),
                accentContrast: ratio(style.getPropertyValue('--accent'), style.getPropertyValue('--background')),
                linkContrast: ratio(style.getPropertyValue('--link'), style.getPropertyValue('--background')),
              };
            })()"""
        )
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766/", help="locally served site URL")
    parser.add_argument("--output", type=Path, default=Path(tempfile.mkdtemp(prefix="congestion-site-qa-")))
    return parser.parse_args()


def run() -> int:
    """Run the full viewport matrix and fallback checks."""
    arguments = parse_arguments()
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    base_url = arguments.url.rstrip("/") + "/"
    profile = Path(tempfile.mkdtemp(prefix="congestion-chrome-profile-"))
    process = subprocess.Popen(
        [
            installed_chrome(),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--remote-debugging-port=0",
            "--remote-allow-origins=*",
            f"--user-data-dir={profile}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    reports: list[dict[str, Any]] = []
    try:
        port = wait_for_debug_port(profile, process)
        devtools = DevToolsSocket(page_websocket_url(port))
        try:
            devtools.call("Page.enable")
            devtools.call("Runtime.enable")
            devtools.call("Log.enable")
            for width, height, network, algorithm, toll, frame, tab, mode in VIEWPORTS:
                set_viewport(devtools, width, height)
                query = (
                    f"?network={network}&algorithm={algorithm}&toll={str(toll).lower()}"
                    f"&frame={frame}&tab={tab}&mode={mode}#replay"
                )
                wait_for_site(devtools, base_url + query)
                matrix = devtools.evaluate("window.__congestionQA.runMatrix()", await_promise=True)
                devtools.evaluate("document.activeElement.blur()")
                devtools.call(
                    "Input.dispatchKeyEvent",
                    {"type": "keyDown", "key": "Tab", "code": "Tab", "windowsVirtualKeyCode": 9},
                )
                devtools.call(
                    "Input.dispatchKeyEvent",
                    {"type": "keyUp", "key": "Tab", "code": "Tab", "windowsVirtualKeyCode": 9},
                )
                checks = page_checks(devtools)
                devtools.evaluate(
                    "new Promise(resolve => {"
                    "const previous = document.documentElement.style.scrollBehavior;"
                    "document.documentElement.style.scrollBehavior = 'auto';"
                    "document.querySelector('#replay').scrollIntoView({block: 'start'});"
                    "requestAnimationFrame(() => requestAnimationFrame(() => {"
                    "document.documentElement.style.scrollBehavior = previous; resolve();"
                    "}));"
                    "})",
                    await_promise=True,
                )
                capture_png(devtools, output / f"replay-{width}x{height}.png")
                reports.append({"viewport": [width, height], "matrix": matrix, "checks": checks})

            set_viewport(devtools, 390, 844)
            devtools.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-reduced-motion", "value": "reduce"}]})
            wait_for_site(devtools, base_url + "?network=grid&algorithm=independent_q&toll=true&frame=final#replay")
            reduced_motion = devtools.evaluate(
                "matchMedia('(prefers-reduced-motion: reduce)').matches"
                " && getComputedStyle(document.documentElement).scrollBehavior === 'auto'"
            )

            devtools.call("Emulation.setScriptExecutionDisabled", {"value": True})
            wait_for_site(devtools, base_url + "#replay", enhanced=False)
            time.sleep(0.2)
            static_fallback = devtools.evaluate(
                "({title: document.querySelector('#condition-title').textContent.trim(),"
                "latency: document.querySelector('#current-latency').textContent.trim(),"
                "svg: Boolean(document.querySelector('#network-view .static-network-edge')),"
                "controlsDisabled: document.querySelector('#network-control').disabled})"
            )
            capture_png(devtools, output / "fallback-no-javascript-390x844.png")

            regular_runtime_errors = list(devtools.runtime_errors)
            devtools.call("Emulation.setScriptExecutionDisabled", {"value": False})
            devtools.call("Emulation.setEmulatedMedia", {"features": []})
            wait_for_site(devtools, base_url + "?qa=data-failure#replay", enhanced=False)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if devtools.evaluate("document.querySelector('#simulation-status').classList.contains('error')"):
                    break
                time.sleep(0.05)
            data_failure = devtools.evaluate(
                "({error: document.querySelector('#simulation-status').classList.contains('error'),"
                "staticSvg: Boolean(document.querySelector('#network-view .static-network-edge')),"
                "reportLink: Boolean(document.querySelector('#simulation-status a[href*=\\\"RESULTS.md\\\"]'))})"
            )
            devtools.evaluate(
                "new Promise(resolve => {"
                "const previous = document.documentElement.style.scrollBehavior;"
                "document.documentElement.style.scrollBehavior = 'auto';"
                "document.querySelector('#replay').scrollIntoView({block: 'start'});"
                "requestAnimationFrame(() => requestAnimationFrame(() => {"
                "document.documentElement.style.scrollBehavior = previous; resolve();"
                "}));"
                "})",
                await_promise=True,
            )
            capture_png(devtools, output / "fallback-data-failure-390x844.png")
            expected_failure_resource_errors = devtools.runtime_errors[len(regular_runtime_errors) :]

            devtools.call("Emulation.setEmulatedMedia", {"media": "print", "features": []})
            wait_for_site(devtools, base_url)
            pdf = devtools.call("Page.printToPDF", {"printBackground": True, "preferCSSPageSize": True})
            (output / "print-check.pdf").write_bytes(base64.b64decode(pdf["data"]))
        finally:
            devtools.close()
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        shutil.rmtree(profile, ignore_errors=True)

    failures: list[str] = []
    for report in reports:
        viewport = report["viewport"]
        matrix = report["matrix"]
        checks = report["checks"]
        if matrix["conditions"] != 32 or matrix["states"] != 96 or matrix["views"] != 384:
            failures.append(f"{viewport}: incomplete replay matrix")
        if matrix["issues"] or matrix["browserErrors"]:
            failures.append(f"{viewport}: {matrix['issues']} {matrix['browserErrors']}")
        if checks["width"] != viewport[0] or checks["height"] != viewport[1]:
            failures.append(f"{viewport}: actual viewport {checks['width']}x{checks['height']}")
        if checks["overflow"] > 1 or not checks["visibleSvg"] or not checks["resultReady"]:
            failures.append(f"{viewport}: failed visible-state checks {checks}")
        if checks["katexCount"] < 10 or not checks["focusOutline"]:
            failures.append(f"{viewport}: failed math/focus checks {checks}")
        if min(checks["textContrast"], checks["accentContrast"], checks["linkContrast"]) < 4.5:
            failures.append(f"{viewport}: failed contrast checks {checks}")
    if not reduced_motion:
        failures.append("reduced-motion behavior was not active")
    if static_fallback != {
        "title": "Pigou · Asynchronous best response · No tolls",
        "latency": "7.5",
        "svg": True,
        "controlsDisabled": True,
    }:
        failures.append(f"no-JavaScript fallback mismatch: {static_fallback}")
    if data_failure != {"error": True, "staticSvg": True, "reportLink": True}:
        failures.append(f"data-failure fallback mismatch: {data_failure}")
    if regular_runtime_errors:
        failures.append(f"DevTools errors before the intentional failure test: {regular_runtime_errors}")

    summary = {
        "output": str(output),
        "reports": reports,
        "reduced_motion": reduced_motion,
        "static_fallback": static_fallback,
        "data_failure": data_failure,
        "expected_failure_resource_errors": expected_failure_resource_errors,
        "failures": failures,
    }
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run())
