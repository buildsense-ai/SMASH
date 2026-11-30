#!/usr/bin/env python3
"""Prompt-hash keyed cache for pinned chat calls (identical prompt => identical temperature-0 request is
never paid for twice; e.g. a Branch arm whose Branch returned no evidence reuses the E2 reader call)."""
from __future__ import annotations

import fcntl
import hashlib
import json
import pathlib
import threading

import sp_lib as sp


class ChatCache:
    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self.lock = threading.Lock()
        self.rows = {r["h"]: r for r in sp.load_jsonl(self.path)}

    @staticmethod
    def key(model: str, messages: list[dict], max_tokens: int, json_mode: bool) -> str:
        blob = json.dumps({"m": model, "msgs": messages, "mt": max_tokens, "j": json_mode}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def call(self, model: str, pin: str, messages: list[dict], *, max_tokens: int, json_mode: bool,
             script: str, stage: str, key: str, extra: dict | None = None) -> dict:
        h = self.key(model, messages, max_tokens, json_mode)
        with self.lock:
            if h in self.rows:
                r = dict(self.rows[h]); r["cache_hit"] = True; r["usd_this_call"] = 0.0
                return r
        raw, usage, meta = sp.chat(model, pin, messages, max_tokens=max_tokens, json_mode=json_mode,
                                   script=script, stage=stage, key=key, extra=extra)
        r = {"h": h, "raw": raw, "usage": usage, "model": meta["model"], "fp": meta["system_fingerprint"],
             "finish_reason": meta["finish_reason"], "usd": sp.cost_of_usage(model, usage)}
        with self.lock:
            self.rows[h] = r
            with open(self.path, "a", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        r = dict(r); r["cache_hit"] = False; r["usd_this_call"] = r["usd"]
        return r
