import json
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _engine import predict


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        params = parse_qs(urlparse(self.path).query)
        smiles = (params.get("smiles") or [""])[0].strip()
        try:
            if not smiles:
                raise ValueError("No SMILES given.")
            body, code = predict(smiles), 200
        except ValueError as exc:
            body, code = {"error": str(exc)}, 400
        except Exception as exc:  # noqa: BLE001
            body, code = {"error": f"{type(exc).__name__}: {exc}"}, 500
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "public, max-age=86400")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
