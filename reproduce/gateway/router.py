#!/usr/bin/env python3
"""OpenAI-compatible model router for re-running the AgentAction-Bench suites.

The suites address models by gateway aliases (`deepseek/deepseek-flash`, `zai/glm-5.4`, ...) and
send every request through the archived accounting proxy
(`p1-live-eval/longmemeval/proxy_hdr.py`), which forwards to one OpenAI-compatible base URL. The
original runs used a private gateway behind that proxy. This router takes its place:

    harness  ->  proxy_hdr.py (ledger, registered port)  ->  router.py  ->  provider APIs

Backends
  live    each alias in the config maps to a provider base URL, the provider's model ID, and the
          environment variable that holds its key; request parameters the provider rejects can be
          dropped per route.
  replay  answers from the archived call records in artifacts/model-calls/*.tar.gz, matched on
          (alias, SHA-256 of the canonical messages). A prompt that is not in the archive gets
          HTTP 404. This tests the whole live path at no cost, and it is how a fresh run can be
          checked against the original prompts.

Usage
    python3 -I router.py --config my-router.json [--port 3510]
    python3 -I router.py --replay ../../artifacts/model-calls/v13-unified.tar.gz [--port 3510]

Standard library only. Listens on 127.0.0.1. Request and response bodies are not logged.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def msgs_sha(messages) -> str:
    """The suites' prompt key: SHA-256 of json.dumps(messages, sort_keys=True)."""
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


class Live:
    def __init__(self, config: dict):
        self.routes = config['routes']
        for alias, r in self.routes.items():
            missing = [k for k in ('base_url', 'model', 'api_key_env') if not r.get(k)]
            if missing:
                raise SystemExit(f'route {alias}: missing {missing}')
            if 'REPLACE_ME' in r['model']:
                raise SystemExit(f'route {alias}: set "model" to the provider model ID (see router.example.json)')
            if not os.environ.get(r['api_key_env']):
                raise SystemExit(f'route {alias}: environment variable {r["api_key_env"]} is not set')

    def handle(self, path: str, body: dict) -> tuple[int, dict, dict]:
        alias = body.get('model')
        r = self.routes.get(alias)
        if r is None:
            return 404, {'error': {'message': f'no route for model {alias!r}'}}, {}
        out = {k: v for k, v in body.items() if k not in set(r.get('drop_params', []))}
        out['model'] = r['model']
        out.update(r.get('set_params', {}))
        req = urllib.request.Request(r['base_url'].rstrip('/') + path, data=json.dumps(out).encode(), method='POST',
                                     headers={'content-type': 'application/json', 'authorization': f'Bearer {os.environ[r["api_key_env"]]}'})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                status, data = resp.status, resp.read()
        except urllib.error.HTTPError as e:
            status, data = e.code, e.read()
        try:
            env = json.loads(data)
        except ValueError:
            env = {'error': {'message': data[:300].decode('utf-8', 'replace')}}
        return status, env, {'X-Magpie-Model': r['model'], 'X-Magpie-Provider': r.get('provider', r['base_url'])}


class Replay:
    def __init__(self, archives: list[str]):
        self.table: dict[tuple[str, str], dict] = {}
        for a in archives:
            with tarfile.open(fileobj=io.BytesIO(gzip.decompress(open(a, 'rb').read())), mode='r:') as tar:
                for m in tar.getmembers():
                    if '/calls/' not in m.name or not m.name.endswith('.json'):
                        continue
                    rec = json.load(tar.extractfile(m))
                    if rec.get('valid', True) and rec.get('content') and rec.get('messages_sha256'):
                        self.table[(rec['model'], rec['messages_sha256'])] = rec
        print(f'replay: {len(self.table)} archived responses', file=sys.stderr)
        self.hits = self.misses = 0
        self.lock = threading.Lock()

    def handle(self, path: str, body: dict) -> tuple[int, dict, dict]:
        rec = self.table.get((body.get('model'), msgs_sha(body.get('messages', []))))
        with self.lock:
            if rec is None:
                self.misses += 1
            else:
                self.hits += 1
        if rec is None:
            return 404, {'error': {'message': 'prompt not in the archived calls'}}, {}
        env = {'id': 'replay', 'object': 'chat.completion', 'model': rec.get('upstream_model') or rec['model'],
               'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': rec['content']}, 'finish_reason': rec.get('finish_reason') or 'stop'}],
               'usage': rec.get('usage')}
        return 200, env, {'X-Magpie-Model': str(rec.get('upstream_model')), 'X-Magpie-Provider': 'replay'}


def serve(backend, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get('content-length') or 0)
            try:
                body = json.loads(self.rfile.read(n) or b'{}')
            except ValueError:
                body = None
            path = self.path[len('/v1'):] if self.path.startswith('/v1/') else None
            if body is None or path is None:
                status, env, hdrs = 400, {'error': {'message': 'expected a JSON body on /v1/...'}}, {}
            else:
                try:
                    status, env, hdrs = backend.handle(path, body)
                except Exception as e:   # transport failure towards the provider
                    status, env, hdrs = 502, {'error': {'message': f'router: {e!r}'[:300]}}, {}
            data = json.dumps(env).encode()
            self.send_response(status)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(data)))
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--config', help='live routes (see router.example.json)')
    g.add_argument('--replay', nargs='+', metavar='ARCHIVE', help='artifacts/model-calls/*.tar.gz')
    ap.add_argument('--port', type=int, default=3510)
    a = ap.parse_args()
    backend = Live(json.load(open(a.config))) if a.config else Replay(a.replay)
    print(f'router on http://127.0.0.1:{a.port}/v1 ({"live" if a.config else "replay"})', file=sys.stderr)
    serve(backend, a.port).serve_forever()
    return 0


if __name__ == '__main__':
    sys.exit(main())
