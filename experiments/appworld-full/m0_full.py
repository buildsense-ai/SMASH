"""Layer 1 fix 2: lossless M0 also for requests whose server handler raised.

Root cause of the Stage 2 `/amazon/product_types` gap: that handler raises inside the in-process TestClient
(`AttributeError: 'NoneType' object has no attribute 'cursor'`). AppWorld's RequestTracker has already appended the
request (so it is in the official logs/api_calls.jsonl), but the exception propagated out of the wrapped
Requester._get before m0.M0Recorder appended its record, leaving an idx gap. M0RecorderFull records such a call with
status=None and response_body={"exception": ...} and then re-raises, so behaviour is unchanged and
api_calls_full[i]["idx"] == i again.
"""
from __future__ import annotations

import copy
import json

from m0 import METHODS, M0Recorder


class M0RecorderFull(M0Recorder):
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

                def record(status, body, exc=None):
                    if len(req.requests) > n0:   # tracked (non-admin) call -> same index as official api_calls.jsonl
                        rec = {"idx": n0, "step": self.step, "method": _m, "url": url, "data": data_copy,
                               "status": status, "response_body": body}
                        if exc is not None:
                            rec["exception"] = exc
                        if ctx is not None:
                            rec["app"], rec["api"] = ctx[0], ctx[1]
                            rec["args"] = ctx[2]
                        self.calls.append(rec)
                try:
                    resp = _orig(url, data=data, client=client, raise_on_failure=False, track=track)
                except Exception as ex:  # noqa: BLE001  server-side handler crash: record, then propagate unchanged
                    msg = f"{type(ex).__name__}: {ex}"[:500]
                    record(None, {"exception": msg}, msg)
                    raise
                text = getattr(resp, "text", "")
                try:
                    body = json.loads(text)
                except Exception:  # noqa: BLE001
                    body = text
                record(resp.status_code, body)
                req.raise_if_failure(resp, raise_on_failure)
                return resp

            setattr(req, "_" + m, wrapped)
