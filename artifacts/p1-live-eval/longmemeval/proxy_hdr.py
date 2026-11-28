"""Accounting proxy (proxy.py + upstream routing headers): identical forwarding; each ledger row also
records X-Magpie-Model / X-Magpie-Provider so auto/ routes have a documented concrete upstream.
Original docstring follows.

Accounting proxy: one measured ledger for every LLM/embedding call.

Clients use base URL  http://127.0.0.1:<port>/t/<system>/<qid>/<stage>/v1
The proxy strips the /t/<system>/<qid>/<stage> tag, forwards to the upstream
OpenAI-compatible base, injects the key from PLEDGEMEM_EVAL_PROVIDER_KEY (clients
never hold it), and appends one JSONL row per request with provider-reported
usage and locally measured latency. Request/response bodies are not logged.
usage: python proxy.py <port> <upstream-base> <ledger.jsonl>
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, UPSTREAM, LEDGER = int(sys.argv[1]), sys.argv[2].rstrip('/'), sys.argv[3]
KEY = os.environ['PLEDGEMEM_EVAL_PROVIDER_KEY'].strip()
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def _forward(self, method):
        parts = self.path.split('/')
        # ['', 't', system, qid, stage, 'v1', ...]
        if len(parts) < 7 or parts[1] != 't' or parts[5] != 'v1':
            self.send_response(404); self.send_header('content-length', '0'); self.end_headers(); return
        system, qid, stage = parts[2], parts[3], parts[4]
        rest = '/' + '/'.join(parts[6:])
        length = int(self.headers.get('content-length') or 0)
        body = self.rfile.read(length) if length else None
        model = None
        if body:
            try:
                model = json.loads(body).get('model')
            except Exception:
                pass
        req = urllib.request.Request(UPSTREAM + rest, data=body, method=method,
                                     headers={'content-type': 'application/json', 'authorization': f'Bearer {KEY}'})
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                status, data, hdrs = resp.status, resp.read(), resp.headers
        except urllib.error.HTTPError as e:
            status, data, hdrs = e.code, e.read(), e.headers
        except Exception as e:  # transport failure
            status, data, hdrs = 599, json.dumps({'error': {'message': f'proxy transport: {e}'}}).encode(), {}
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        usage, upstream_model = None, None
        try:
            env = json.loads(data)
            usage, upstream_model = env.get('usage'), env.get('model')
        except Exception:
            pass
        row = {'ts': time.time(), 'system': system, 'qid': qid, 'stage': stage, 'endpoint': rest, 'model': model,
               'upstream_model': upstream_model, 'status': status, 'latency_ms': latency_ms, 'usage': usage,
               'route_model': hdrs.get('X-Magpie-Model'), 'route_provider': hdrs.get('X-Magpie-Provider')}
        with LOCK, open(LEDGER, 'a') as f:
            f.write(json.dumps(row) + '\n')
        self.send_response(status)
        self.send_header('content-type', 'application/json')
        self.send_header('content-length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        self._forward('POST')

    def do_GET(self):
        self._forward('GET')


ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
