"""Lossless M0 capture around AppWorld's Requester.

Wraps requester._request (to know app/api names + endpoint template) and requester._get/_post/_put/_patch/_delete
(to capture status + full response body). Behaviour is unchanged: the original method is called with
raise_on_failure=False and the original raise_if_failure() is applied afterwards, exactly as the last line of
every Requester._<method>. `_put/_patch` get an explicit client=requester.client (upstream forgets the
`client = client or self.client` default there).
Indices are the positions in requester.request_tracker.requests, so api_calls_full[idx] aligns 1:1 with
AppWorld's official logs/api_calls.jsonl.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

METHODS = ("get", "post", "put", "patch", "delete")


class M0Recorder:
    def __init__(self, world):
        self.world = world
        self.req = world.requester
        self.calls: list[dict] = []
        self.step_map: list[dict] = []
        self.step = 0
        self._ctx = None
        self.db_diffs: list[dict] = []
        self._db_dir = Path(world.output_db_home_path_on_disk)
        self._db_prev = self._db_snapshot()
        self._wrap()

    def _db_snapshot(self) -> dict[str, list[str]]:
        snap = {}
        for p in sorted(self._db_dir.glob("*.jsonl")):
            snap[p.stem] = p.read_text().splitlines()
        return snap

    def _record_db_diff(self) -> None:
        cur = self._db_snapshot()
        for app in sorted(set(cur) | set(self._db_prev)):
            a, b = self._db_prev.get(app, []), cur.get(app, [])
            if a == b:
                continue
            sa, sb = set(a), set(b)
            self.db_diffs.append({"step": self.step, "app": app,
                                  "added": [l for l in b if l not in sa], "removed": [l for l in a if l not in sb]})
        self._db_prev = cur

    def _wrap(self):
        req = self.req
        orig_request = req._request

        def _request(_app_name, _api_name, client=None, raise_on_failure=None, track=True, **data):
            prev = self._ctx
            self._ctx = (_app_name, _api_name, copy.deepcopy(data))
            try:
                return orig_request(_app_name=_app_name, _api_name=_api_name, client=client,
                                    raise_on_failure=raise_on_failure, track=track, **data)
            finally:
                self._ctx = prev

        req._request = _request
        for m in METHODS:
            orig = getattr(req, "_" + m)

            def wrapped(url, data=None, client=None, raise_on_failure=None, track=True, _orig=orig, _m=m):
                if _m in ("put", "patch") and client is None:
                    client = req.client
                n0 = len(req.requests)
                data_copy = copy.deepcopy(data)
                ctx = self._ctx
                resp = _orig(url, data=data, client=client, raise_on_failure=False, track=track)
                if len(req.requests) > n0:  # tracked (non-admin) call -> same index as official api_calls.jsonl
                    text = getattr(resp, "text", "")
                    try:
                        body = json.loads(text)
                    except Exception:  # noqa: BLE001
                        body = text
                    rec = {"idx": n0, "step": self.step, "method": _m, "url": url,
                           "data": data_copy, "status": resp.status_code, "response_body": body}
                    if ctx is not None:
                        rec["app"], rec["api"] = ctx[0], ctx[1]
                        rec["args"] = ctx[2]  # incl. path params, before path substitution
                    self.calls.append(rec)
                req.raise_if_failure(resp, raise_on_failure)
                return resp

            setattr(req, "_" + m, wrapped)

    def execute(self, code: str) -> tuple[str, int, int]:
        """world.execute(code) with exact step -> [api_call_idx_start, api_call_idx_end) mapping."""
        self.step += 1
        start = len(self.req.requests)
        out = self.world.execute(code)
        end = len(self.req.requests)
        self._record_db_diff()  # AppWorld rewrites dbs/*.jsonl (changes since base) after every execute
        self.step_map.append({"step": self.step, "api_call_idx_start": start, "api_call_idx_end": end})
        return out, start, end

    def calls_in(self, start: int, end: int) -> list[dict]:
        return [c for c in self.calls if start <= c["idx"] < end]

    def dump(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "api_calls_full.jsonl", "w") as f:
            for c in self.calls:
                f.write(json.dumps(c, default=str, ensure_ascii=False) + "\n")
        with open(out_dir / "step_map.jsonl", "w") as f:
            for s in self.step_map:
                f.write(json.dumps(s) + "\n")
        with open(out_dir / "db_diffs.jsonl", "w") as f:
            for d in self.db_diffs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
