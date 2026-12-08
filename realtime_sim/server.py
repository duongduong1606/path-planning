"""Multi-threaded HTTP server for Real-Time HWA & ELK/LKA Visual Simulation."""

from __future__ import annotations

import json
import mimetypes
import os
import pathlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from realtime_sim.scenarios import list_scenarios_meta
from realtime_sim.sim_engine import RealtimeSimEngine

PORT = int(os.environ.get("PORT", 8766))
WEB_DIR = pathlib.Path(__file__).resolve().parent / "web"

ENGINE = RealtimeSimEngine()


class SimHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format: str, *args) -> None:
        # Suppress noisy per-frame 40 Hz HTTP access logs
        return

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/scenarios":
            self._send_json({"scenarios": list_scenarios_meta(), "state": ENGINE.last_snapshot})
            return
        if parsed.path == "/api/state":
            self._send_json(ENGINE.last_snapshot)
            return

        rel = parsed.path.lstrip("/") or "index.html"
        target = (WEB_DIR / rel).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self.send_error(404, "Not found")
            return
        ctype, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            body = {}

        if parsed.path == "/api/step":
            try:
                steps = max(1, min(10, int(body.get("steps", 1))))
                snap = ENGINE.last_snapshot
                for _ in range(steps):
                    snap = ENGINE.step()
                self._send_json(snap)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if parsed.path == "/api/control":
            try:
                action = body.get("action")
                if action == "set_hwa":
                    ENGINE.set_hwa_enabled(bool(body.get("enabled", True)))
                elif action == "set_scenario":
                    ENGINE.reset(scenario_key=body.get("scenario"), variants=body.get("variants"))
                elif action == "set_variants":
                    ENGINE.set_variants(body.get("variants", {}))
                elif action == "set_vehicle_profile":
                    ENGINE.set_vehicle_profile(str(body.get("profile", "VP-0")))
                elif action == "set_hwa_engine":
                    ENGINE.set_hwa_engine(str(body.get("engine", "hfsm_v28")))
                elif action == "set_cilqr_tuning":
                    ENGINE.set_cilqr_tuning(body.get("tuning", {}))
                elif action == "reset_cilqr_tuning":
                    ENGINE.reset_cilqr_tuning()
                elif action == "reset":
                    ENGINE.reset()
                elif action == "nudge":
                    ENGINE.trigger_nudge(float(body.get("dir", 1.0)))
                self._send_json(ENGINE.last_snapshot)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        self.send_error(404, "Unknown API endpoint")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), SimHandler)
    print(f"Real-Time HWA & ELK/LKA Simulation running at http://127.0.0.1:{PORT}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down simulation server.")
        server.server_close()


if __name__ == "__main__":
    main()
