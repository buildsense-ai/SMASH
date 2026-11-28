"""Serve a disposable copy of an ingested PowerContext benchmark database on loopback."""
import argparse
import base64
from contextlib import asynccontextmanager, closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
from threading import Thread

import uvicorn
from dotenv import load_dotenv
from powercontext.server.app import create_app
from powercontext.server.settings import ServerSettings
from powercontext.builtin.runtime import BuiltinConfig, MemoryExtractionProfile, RuntimeConfig, open_builtin_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('donor', type=Path, help='Upstream run directory containing state.sqlite3')
    parser.add_argument('scratch', type=Path, help='New isolated server directory')
    parser.add_argument('--port', type=int, default=39670)
    parser.add_argument('--embed', type=Path, required=True, help='Batch encoder used when building this donor')
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=False)
    db = args.scratch.resolve()/'state.sqlite3'
    with closing(sqlite3.connect((args.donor/'state.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as source, closing(sqlite3.connect(db)) as target:
        source.backup(target)
    load_dotenv(args.donor.parent/'benchmark.env', override=True)

    class Embed(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            batch = payload['input']
            vectors = json.loads(subprocess.check_output([args.embed],text=True,input=json.dumps([batch] if isinstance(batch,str) else batch)))
            if payload.get('encoding_format') == 'base64':
                vectors = [base64.b64encode(struct.pack('<512f',*v)).decode() for v in vectors]
            data = json.dumps(dict(object='list',model=payload['model'],data=[dict(index=i,object='embedding',embedding=v) for i,v in enumerate(vectors)],usage=dict(prompt_tokens=0,total_tokens=0))).encode()
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def log_message(self,*args):
            pass

    with ThreadingHTTPServer(('127.0.0.1',0), Embed) as embedding:
        Thread(target=embedding.serve_forever,daemon=True).start()
        os.environ.update(POWERCONTEXT_SERVER_DATABASE_KIND='sqlite',POWERCONTEXT_SERVER_DATABASE_URL='sqlite+aiosqlite:///'+str(db),
                          POWERCONTEXT_SERVER_INFERENCE_EMBEDDING_BASE_URL=f'http://127.0.0.1:{embedding.server_port}/v1',
                          POWERCONTEXT_SERVER_DASHBOARD_ENABLED='false',POWERCONTEXT_SERVER_MCP_ENABLED='false')
        os.environ.setdefault('OPENAI_API_KEY','local-benchmark')
        settings = ServerSettings()
        config = BuiltinConfig(database=settings.database, inference=settings.inference,
            runtime=RuntimeConfig(memory_extraction_profile=MemoryExtractionProfile.CONVERSATION, dream_enabled=False))

        @asynccontextmanager
        async def lifespan(app):
            async with open_builtin_runtime(config) as runtime:
                if runtime.artifact_processing_supervisor:
                    await runtime.artifact_processing_supervisor.close()
                app.state.application = runtime
                yield

        # Use the upstream HTTP adapter over the same embedded Runtime as its benchmark.
        app = create_app(lifespan=lifespan, access_mode='disabled')
        # Record the exact body returned to Pi for each prepare, including legitimate empty results.
        async def traced(scope,receive,send):
            if scope['type'] != 'http' or scope['path'] != '/v1/context/prepare':
                return await app(scope,receive,send)
            req, resp = bytearray(), bytearray()
            async def request():
                msg = await receive()
                req.extend(msg.get('body',b''))
                return msg
            async def response(msg):
                resp.extend(msg.get('body',b''))
                await send(msg)
            await app(scope,request,response)
            with (args.scratch/'receipts.jsonl').open('a') as trace:
                print(json.dumps(dict(request=json.loads(req),response=json.loads(resp))),file=trace)
        uvicorn.run(traced,host='127.0.0.1',port=args.port,access_log=False)


if __name__=='__main__':
    main()
