#!/usr/bin/env python3
"""Preview static/newVersion at http://127.0.0.1:8416/."""

import argparse
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from contact_routes import LEGACY_CONTACT_ROUTES


SITE_ROOT = Path(__file__).resolve().parents[1] / "static" / "newVersion"


class PreviewHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_head(self):
        url = urlsplit(self.path)
        target = LEGACY_CONTACT_ROUTES.get(url.path.rstrip("/"))
        if target is None:
            return super().send_head()
        # A Location without a fragment lets the browser carry the QR key locally.
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", urlunsplit(("", "", target, url.query, "")))
        self.send_header("Content-Length", "0")
        self.end_headers()
        return None

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_error(self, code, message=None, explain=None):
        if code == HTTPStatus.NOT_FOUND and self.command in {"GET", "HEAD"}:
            try:
                page = (Path(self.directory) / "404.html").read_bytes()
            except OSError:
                pass
            else:
                self.send_response(code)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                if self.command == "GET":
                    self.wfile.write(page)
                return
        super().send_error(code, message, explain)

    def list_directory(self, path):
        self.send_error(HTTPStatus.NOT_FOUND)
        return None

    def log_request(self, code="-", size="-"):
        if isinstance(code, int) and code >= 400:
            super().log_request(code, size)


class PreviewServer(ThreadingHTTPServer):
    request_queue_size = 128


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8416)
    args = parser.parse_args()
    handler = partial(PreviewHandler, directory=str(SITE_ROOT))
    with PreviewServer(("127.0.0.1", args.port), handler) as server:
        print(f"Serving {SITE_ROOT} at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
