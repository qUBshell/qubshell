#!/usr/bin/env python3
# Copyright 2026 qUBshell
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Profile dashboard and terminal stats helper for cProfile dumps."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import pstats
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse


DEFAULT_DASHBOARD_HOST = "127.0.0.1"
DEFAULT_DASHBOARD_PORT = 8765
DEFAULT_SNAKEVIZ_HOST = "127.0.0.1"
DEFAULT_SNAKEVIZ_PORT = 8080


def profile_files(profile_dir: Path, tag: str | None = None) -> list[Path]:
    pattern = f"{tag}-*.prof" if tag else "*.prof"
    return sorted(profile_dir.glob(pattern), key=lambda path: (path.stat().st_mtime, path.name), reverse=True)


def snakeviz_url(host: str, port: int, profile_path: Path) -> str:
    return f"http://{host}:{port}/snakeviz/{quote(str(profile_path), safe='')}"


def stats(profile_dir: Path, tag: str, sort_key: str, top_n: int) -> None:
    files = profile_files(profile_dir, tag)
    if not files:
        raise SystemExit(f"No profile dumps found in {profile_dir} for tag {tag}")

    for profile_path in files:
        print(f"\n== {profile_path} ==")
        stats_obj = pstats.Stats(str(profile_path))
        stats_obj.sort_stats(sort_key).print_stats(top_n)


class DashboardState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.process: subprocess.Popen[str] | None = None
        self.current_profile: Path | None = None


STATE = DashboardState()


def _terminate_process(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return

    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=3)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=3)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


def _wait_for_port(host: str, port: int, proc: subprocess.Popen[str], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None

    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=1)
            message = stderr.strip() or stdout.strip() or "unknown error"
            raise RuntimeError(f"SnakeViz exited early: {message}")

        try:
            with socket.create_connection((host, port), timeout=0.25):
                return
        except OSError as exc:
            last_error = exc
            time.sleep(0.1)

    raise RuntimeError(f"Timed out waiting for SnakeViz on {host}:{port}: {last_error}")


def _start_snakeviz(profile_path: Path, host: str, port: int) -> subprocess.Popen[str]:
    command = [
        sys.executable,
        "-m",
        "snakeviz",
        "--server",
        "-H",
        host,
        "-p",
        str(port),
        str(profile_path),
    ]
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    _wait_for_port(host, port, proc)
    return proc


def select_profile(profile_dir: Path, profile_name: str, snakeviz_host: str, snakeviz_port: int) -> dict[str, str]:
    profile_path = (profile_dir / profile_name).resolve()
    if not profile_path.is_file():
        raise FileNotFoundError(profile_name)
    viewer_url = snakeviz_url(snakeviz_host, snakeviz_port, profile_path)

    with STATE.lock:
        if STATE.process is not None and STATE.current_profile == profile_path and STATE.process.poll() is None:
            return {"profile": profile_name, "url": viewer_url}

        _terminate_process(STATE.process)
        STATE.process = _start_snakeviz(profile_path, snakeviz_host, snakeviz_port)
        STATE.current_profile = profile_path

    return {"profile": profile_name, "url": viewer_url}


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "ProfileDashboard/1.0"

    @property
    def dashboard_config(self) -> argparse.Namespace:
        return self.server.dashboard_config  # type: ignore[attr-defined]

    def _send_json(self, payload: dict[str, object], status: int = 200) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_text(self, content: str, content_type: str = "text/html; charset=utf-8") -> None:
        data = content.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_html(self) -> str:
        html_path = Path(__file__).with_name("profiles.html")
        return html_path.read_text(encoding="utf-8")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)

        if parsed.path in {"/", "/profiles.html"}:
            self._send_text(self._read_html())
            return

        if parsed.path == "/api/profiles":
            files = [path.name for path in profile_files(Path(self.dashboard_config.profile_dir))]
            current = None
            with STATE.lock:
                if STATE.current_profile is not None:
                    current = STATE.current_profile.name
            self._send_json({"profiles": files, "current": current})
            return

        if parsed.path == "/api/current":
            current = None
            with STATE.lock:
                if STATE.current_profile is not None:
                    current = STATE.current_profile.name
            self._send_json({"current": current})
            return

        if parsed.path == "/api/select":
            query = parse_qs(parsed.query)
            profile_name = query.get("profile", [""])[0]
            if not profile_name:
                self._send_json({"error": "profile is required"}, status=400)
                return

            try:
                result = select_profile(
                    Path(self.dashboard_config.profile_dir),
                    profile_name,
                    self.dashboard_config.snakeviz_host,
                    self.dashboard_config.snakeviz_port,
                )
            except FileNotFoundError:
                self._send_json({"error": f"unknown profile: {profile_name}"}, status=404)
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=500)
                return

            self._send_json(result)
            return

        self.send_error(404, "Not found")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True


def serve_dashboard(profile_dir: Path, dashboard_host: str, dashboard_port: int, snakeviz_host: str, snakeviz_port: int, open_browser: bool) -> None:
    server = DashboardServer((dashboard_host, dashboard_port), DashboardHandler)
    server.dashboard_config = argparse.Namespace(  # type: ignore[attr-defined]
        profile_dir=str(profile_dir),
        snakeviz_host=snakeviz_host,
        snakeviz_port=snakeviz_port,
    )

    def cleanup() -> None:
        with STATE.lock:
            _terminate_process(STATE.process)

    atexit.register(cleanup)

    if open_browser:
        webbrowser.open(f"http://{dashboard_host}:{dashboard_port}/")

    print(f"Profile dashboard running at http://{dashboard_host}:{dashboard_port}/")
    print(f"Using profile dumps from {profile_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cleanup()
        server.server_close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    stats_parser = subparsers.add_parser("stats", help="Print terminal stats for profile dumps")
    stats_parser.add_argument("--profile-dir", default=".profiles")
    stats_parser.add_argument("--tag", default="latest")
    stats_parser.add_argument("--sort", default="cumtime")
    stats_parser.add_argument("--top", type=int, default=15)

    serve_parser = subparsers.add_parser("serve", help="Serve the profile dashboard")
    serve_parser.add_argument("--profile-dir", default=".profiles")
    serve_parser.add_argument("--dashboard-host", default=DEFAULT_DASHBOARD_HOST)
    serve_parser.add_argument("--dashboard-port", type=int, default=DEFAULT_DASHBOARD_PORT)
    serve_parser.add_argument("--snakeviz-host", default=DEFAULT_SNAKEVIZ_HOST)
    serve_parser.add_argument("--snakeviz-port", type=int, default=DEFAULT_SNAKEVIZ_PORT)
    serve_parser.add_argument("--no-browser", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile_dir = Path(args.profile_dir).resolve()

    if args.command == "stats":
        stats(profile_dir, args.tag, args.sort, args.top)
        return

    serve_dashboard(
        profile_dir=profile_dir,
        dashboard_host=args.dashboard_host,
        dashboard_port=args.dashboard_port,
        snakeviz_host=args.snakeviz_host,
        snakeviz_port=args.snakeviz_port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()