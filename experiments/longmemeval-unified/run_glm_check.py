#!/usr/bin/env python3
"""Cross-family zai/glm-5.3-flash check on heldout_subset.json (100 Q) importing frozen lme_u_core/lme_u_eval."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lme_u_core as C  # noqa: E402
import lme_u_eval as E  # noqa: E402


def main() -> None:
    E._verify_freeze()
    orig_llm = C.llm_call_cached

    def safe_glm_call(cache_path, body, *, ledger=C.LEDGER, validator=None, pinned_suffix=None, tries=5, timeout=120):
        try:
            return orig_llm(
                cache_path,
                body,
                ledger=ledger,
                validator=validator,
                pinned_suffix=pinned_suffix,
                tries=tries,
                timeout=timeout,
            )
        except RuntimeError as exc:
            msg = str(exc)
            if "http_400" in msg and "contentFilter" in msg and body.get("model") == C.MODEL_GLM:
                return {
                    "model": C.MODEL_GLM,
                    "content": json.dumps({"action": "final", "mode": "direct", "answer": "[PROVIDER_CONTENT_FILTER_400]"}),
                    "usage": {},
                    "valid": True,
                    "provider_blocked": True,
                }
            raise

    C.llm_call_cached = safe_glm_call
    ds = C.load_dataset()
    ho = json.loads(C.HELDOUT_SUBSET_PATH.read_text(encoding="utf-8"))
    qids = sorted(q["question_id"] for q in ho["questions"])
    C.LEDGER.dry = False

    p_flat, g_flat = E.run_arm_on_qids(
        "flat_m0_fts5_16k",
        C.MODEL_GLM,
        "flat_m0_fts5_16k_glm_ho100",
        qids,
        ds,
        C.LEDGER,
        workers=16,
        judge_workers=8,
    )
    p_wd, g_wd = E.run_arm_on_qids(
        "smash_pull_watchdog",
        C.MODEL_GLM,
        "smash_pull_watchdog_glm_ho100",
        qids,
        ds,
        C.LEDGER,
        workers=16,
        judge_workers=8,
    )
    print("\n=== GLM CROSS-FAMILY (heldout100) ===", flush=True)
    print("glm flat:", json.dumps(E.summarize_split(qids, g_flat, p_flat, ds), indent=2))
    print("glm wd  :", json.dumps(E.summarize_split(qids, g_wd, p_wd, ds), indent=2))
    print("mcnemar :", json.dumps(C.paired_mcnemar(
        {q: int(g_wd[q]["score"]) for q in qids},
        {q: int(g_flat[q]["score"]) for q in qids},
    ), indent=2))
    print("Ledger:", json.dumps(C.LEDGER.reconcile(), indent=2))


if __name__ == "__main__":
    main()
