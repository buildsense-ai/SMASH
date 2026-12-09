"""R24 §4 frozen split of AppWorld test_challenge: 139 scenario IDs sorted by SHA-256 hex; first 46 = TC-dev (138 tasks),
other 93 = TC-hold (279 tasks). Writes runs/appworld-m0sup/split.json. $0, reads only data/datasets/test_challenge.txt."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "runs" / "bench-recon" / "appworld-check" / "data"
OUT = ROOT / "runs" / "appworld-m0sup" / "split.json"


def make() -> dict:
    tids = [l.strip() for l in (DATA / "datasets" / "test_challenge.txt").read_text().splitlines() if l.strip()]
    scen = sorted({t.split("_")[0] for t in tids}, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    dev_s, hold_s = scen[:46], scen[46:]
    assert len(scen) == 139 and dev_s[0] == "fddb6b6" and dev_s[45] == "d8e490b", (len(scen), dev_s[0], dev_s[45])
    dev = [t for t in tids if t.split("_")[0] in set(dev_s)]
    hold = [t for t in tids if t.split("_")[0] in set(hold_s)]
    assert len(dev) == 138 and len(hold) == 279
    body = {"dev_scenarios": dev_s, "hold_scenarios": hold_s, "tc_dev": dev, "tc_hold": hold}
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def load() -> dict:
    return json.loads(OUT.read_text())


if __name__ == "__main__":
    b = make()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(b, indent=1))
    print(f"TC-dev {len(b['tc_dev'])} tasks / {len(b['dev_scenarios'])} scen (first {b['dev_scenarios'][0]}, 46th "
          f"{b['dev_scenarios'][45]}); TC-hold {len(b['tc_hold'])}; sha256 {b['sha256'][:16]}")
