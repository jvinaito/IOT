import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from camera_preview import CAMERAS, read_preview
from parking_store import dashboard_data, initialize


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            body = Path(__file__).with_name("dashboard.html").read_bytes()
            content_type = "text/html; charset=utf-8"
        elif path == "/api/dashboard":
            body = json.dumps(dashboard_data(), ensure_ascii=False).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif path in {f"/api/cameras/{name}.jpg" for name in CAMERAS}:
            body = read_preview(path.rsplit("/", 1)[-1].removesuffix(".jpg"))
            if body is None:
                self.send_response(503)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            content_type = "image/jpeg"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    initialize()
    with ThreadingHTTPServer(("127.0.0.1", 8765), Dashboard) as server:
        print("http://127.0.0.1:8765", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
