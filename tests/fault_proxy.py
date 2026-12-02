"""A local HTTP proxy in front of the Claude API that breaks requests on cue.

The agents' Claude Code process is pointed at it with ANTHROPIC_BASE_URL, so
faults hit the real network path without touching the code under test.

    proxy = FaultProxy(script=["ok", "ok", "529", "cut", "ok"])
    proxy.start()            # proxy.url -> http://127.0.0.1:<port>
    ...                      # every POST /v1/messages takes the next action
    proxy.stop()

Actions for the n-th model request (after the script runs out: `default`):
  ok     forward unchanged
  <code> answer with that HTTP status and an API-style error body (429, 500, 529)
  cut    forward, but drop the connection partway through the streamed reply
"""

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "api.anthropic.com"
_HOP = {"host", "connection", "keep-alive", "transfer-encoding", "content-length",
        "accept-encoding", "proxy-connection", "upgrade", "te", "trailer"}


class FaultProxy:
    def __init__(self, script: list[str] | None = None, default: str = "ok"):
        self.script = list(script or [])
        self.default = default
        self.log: list[str] = []  # one line per model request: "<n> <action> <status>"
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self):
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self):
        self._server.shutdown()

    def set(self, script: list[str], default: str | None = None):
        with self._lock:
            self.script = list(script)
            if default is not None:
                self.default = default

    def _next_action(self) -> tuple[int, str]:
        with self._lock:
            action = self.script.pop(0) if self.script else self.default
            self.log.append(action)
            return len(self.log), action

    def _handler(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # keep test output clean
                pass

            def _forward(self, cut: bool):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP}
                headers["Accept-Encoding"] = "identity"
                up = http.client.HTTPSConnection(UPSTREAM, timeout=600)
                up.request(self.command, self.path, body=body, headers=headers)
                resp = up.getresponse()
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in _HOP:
                        self.send_header(k, v)
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                sent = 0
                while chunk := resp.read1(8192):
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                    sent += len(chunk)
                    if cut and sent > 600:  # mid-stream: no final chunk, just hang up
                        self.close_connection = True
                        self.connection.shutdown(2)
                        up.close()
                        return resp.status
                self.wfile.write(b"0\r\n\r\n")
                up.close()
                return resp.status

            def _handle(self):
                is_model_call = self.command == "POST" and self.path.split("?")[0] == "/v1/messages"
                if not is_model_call:
                    try:
                        self._forward(cut=False)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                n, action = proxy._next_action()
                if action.isdigit():
                    self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    kind = {429: "rate_limit_error", 529: "overloaded_error"}.get(int(action), "api_error")
                    body = json.dumps({"type": "error", "error": {"type": kind, "message": f"injected {action}"}}).encode()
                    self.send_response(int(action))
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    if action == "429":
                        self.send_header("retry-after", "1")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                try:
                    self._forward(cut=(action == "cut"))
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client hung up first (e.g. it gave up and retried)

            do_POST = do_GET = do_PUT = do_DELETE = do_PATCH = _handle

        return Handler
