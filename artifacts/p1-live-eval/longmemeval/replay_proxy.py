"""Record/replay proxy for the held-out Dual Branch stages (no benchmark logic).

The pinned dual_v2/dual_v2p build_context issue every model call before reading the Diary
(the Diary only sets branch_cap after the last call), so their requests are Diary-independent.
Branch staging (branch_stage.py) runs them early through this proxy: a cache miss is forwarded
to the accounting proxy (ledger.jsonl, counted once) and a 200 response is recorded. The
authoritative pinned run with the real Diary then sends byte-identical requests and is answered
from the record with no upstream call. Only systems pledgemem_dual_v2 / pledgemem_dual_v2p are recorded.
usage: python replay_proxy.py <port> <accounting-proxy-base> <cache-dir> <replay-ledger.jsonl>
"""
import gzip
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT, UPSTREAM, CACHE, LEDGER = int(sys.argv[1]), sys.argv[2].rstrip('/'), Path(sys.argv[3]), Path(sys.argv[4])
RECORDED = {'pledgemem_dual_v2', 'pledgemem_dual_v2p'}
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def do_POST(self):
        parts = self.path.split('/')
        system, qid, stage = (parts[2], parts[3], parts[4]) if len(parts) > 4 and parts[1] == 't' else (None, None, None)
        length = int(self.headers.get('content-length') or 0)
        body = self.rfile.read(length) if length else b''
        key = hashlib.sha256(self.path.encode() + b'\0' + body).hexdigest()
        path = CACHE / str(qid) / f'{key}.json.gz'
        hit = system in RECORDED and path.exists()
        if hit:
            status, data = 200, gzip.decompress(path.read_bytes())
        else:
            req = urllib.request.Request(UPSTREAM + self.path, data=body, method='POST', headers={'content-type': 'application/json'})
            try:
                with urllib.request.urlopen(req, timeout=900) as r:
                    status, data = r.status, r.read()
            except urllib.error.HTTPError as e:
                status, data = e.code, e.read()
            except Exception as e:
                status, data = 599, json.dumps({'error': {'message': f'replay transport: {e}'}}).encode()
            if system in RECORDED and status == 200:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f'.{threading.get_ident()}.tmp')
                tmp.write_bytes(gzip.compress(data, 3))
                tmp.replace(path)
        with LOCK, open(LEDGER, 'a') as f:
            f.write(json.dumps({'ts': time.time(), 'system': system, 'qid': qid, 'stage': stage, 'key': key,
                                'hit': hit, 'status': status, 'recorded': system in RECORDED}) + '\n')
        self.send_response(status)
        self.send_header('content-type', 'application/json')
        self.send_header('content-length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
