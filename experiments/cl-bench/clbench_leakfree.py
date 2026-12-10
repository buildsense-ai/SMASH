"""Per-instance git-history stripping for CL-Bench `codebase_adaptation`.

After the upstream harness checks out `base_commit` and applies `test_patch`
to the working tree, STRIP_SCRIPT deletes every ref, tag, reflog, stash,
pseudo-ref, `.keep` file, and commit-graph inside the agent container, leaves
HEAD detached at `base_commit`, and runs `git gc --prune=now`. VERIFY_SCRIPT
fails closed (raises LeakStripError) unless 0 refs, `git rev-list --all
--reflog --not HEAD` is empty, and every commit object in the ODB is an
ancestor of HEAD.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import subprocess
import sys
from typing import Callable, Optional

TASK_MODULE = "src.tasks.codebase_adaptation.task"
OK_MARKER = "LEAKFREE_OK"
ENV_FLAG = "SMASH_CL_LEAK_STRIP"

STRIP_SCRIPT = r"""
set -eu
GITDIR=$(git rev-parse --git-dir)
BASE=$(git rev-parse --verify 'HEAD^{commit}')
if [ -s "$GITDIR/objects/info/alternates" ]; then echo "LEAKFREE_FAIL alternates present"; exit 3; fi
git stash clear >/dev/null 2>&1 || true
git update-ref --no-deref HEAD "$BASE"
git for-each-ref --format='%(refname)' | while read -r ref; do git update-ref --no-deref -d "$ref"; done
rm -f "$GITDIR/ORIG_HEAD" "$GITDIR/FETCH_HEAD" "$GITDIR/MERGE_HEAD" "$GITDIR/CHERRY_PICK_HEAD" \
      "$GITDIR/REVERT_HEAD" "$GITDIR/AUTO_MERGE" "$GITDIR/packed-refs"
rm -f "$GITDIR"/BISECT_* 2>/dev/null || true
rm -rf "$GITDIR/logs" "$GITDIR/refs/original" "$GITDIR/rr-cache" "$GITDIR/shallow"
rm -f "$GITDIR"/objects/pack/*.keep "$GITDIR/objects/info/commit-graph" 2>/dev/null || true
rm -rf "$GITDIR/objects/info/commit-graphs"
git reflog expire --expire=now --all >/dev/null 2>&1 || true
git -c gc.cruftPacks=false -c gc.writeCommitGraph=false -c gc.reflogExpire=now \
    -c gc.reflogExpireUnreachable=now gc --prune=now --quiet
git prune --expire=now
echo "LEAKFREE_STRIPPED $BASE"
"""

VERIFY_SCRIPT = r"""
set -eu
BASE=$(git rev-parse --verify 'HEAD^{commit}')
NREFS=$(git for-each-ref | wc -l | tr -d ' ')
EXTRA=$(git rev-list --all --reflog --not "$BASE" | wc -l | tr -d ' ')
TMPA=$(mktemp); TMPB=$(mktemp)
git cat-file --batch-all-objects --batch-check='%(objecttype) %(objectname)' | awk '$1=="commit"{print $2}' | sort -u > "$TMPA"
git rev-list "$BASE" | sort -u > "$TMPB"
ORPHAN=$(comm -23 "$TMPA" "$TMPB" | wc -l | tr -d ' ')
NCOMMITS=$(wc -l < "$TMPA" | tr -d ' ')
rm -f "$TMPA" "$TMPB"
echo "refs=$NREFS extra=$EXTRA orphan_commits=$ORPHAN odb_commits=$NCOMMITS base=$BASE"
if [ "$NREFS" = 0 ] && [ "$EXTRA" = 0 ] && [ "$ORPHAN" = 0 ]; then echo "LEAKFREE_OK"; else echo "LEAKFREE_FAIL"; exit 4; fi
"""


class LeakStripError(RuntimeError):
    """The agent container could not be proven free of post-base git history."""


def strip_and_verify(exec_fn: Callable[[str], tuple[int, str]]) -> str:
    """Run strip then verify through `exec_fn(script) -> (returncode, output)`."""
    rc, out = exec_fn(STRIP_SCRIPT)
    if rc != 0:
        raise LeakStripError(f"strip failed rc={rc}: {out[-400:]}")
    rc, out = exec_fn(VERIFY_SCRIPT)
    if rc != 0 or OK_MARKER not in out:
        raise LeakStripError(f"leak verification failed rc={rc}: {out[-400:]}")
    lines = [l for l in out.strip().splitlines() if l.startswith("refs=")]
    return lines[-1] if lines else out.strip()


def sanitized_git_env(base: Optional[dict] = None) -> dict:
    env = dict(os.environ if base is None else base)
    env.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_EDITOR": "true",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
        }
    )
    return env


def local_exec(repo: str, env: Optional[dict] = None) -> Callable[[str], tuple[int, str]]:
    env = sanitized_git_env(env)

    def run(script: str) -> tuple[int, str]:
        p = subprocess.run(
            ["bash", "-c", script],
            cwd=repo,
            text=True,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
        return p.returncode, p.stdout

    return run


def docker_exec(
    container_id: str, cwd: str, docker_executable: str = "docker", timeout: int = 600
) -> Callable[[str], tuple[int, str]]:
    def run(script: str) -> tuple[int, str]:
        p = subprocess.run(
            [docker_executable, "exec", "-w", cwd, container_id, "/bin/bash", "-c", script],
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        return p.returncode, p.stdout

    return run


STRIP_LOG: list[dict] = []


def patch_task_class(cls, exec_factory: Optional[Callable] = None) -> None:
    """Wrap cls._initialize_generic_pr_workspace so every episode starts leak-free."""
    if getattr(cls, "_smash_leakfree_patched", False):
        return
    original = cls._initialize_generic_pr_workspace

    def _initialize_generic_pr_workspace(self, instance):
        original(self, instance)
        env = getattr(self, "_env", None)
        cid = getattr(env, "container_id", None)
        if not cid:
            raise LeakStripError("no agent container to strip")
        raw = getattr(instance, "raw_data", {}) or {}
        cwd = raw.get("workdir", "/testbed")
        factory = exec_factory or (lambda c, w: docker_exec(c, w))
        line = strip_and_verify(factory(cid, cwd))
        STRIP_LOG.append({"instance_id": getattr(instance, "instance_id", None), "verify": line})
        sys.stderr.write(f"[smash-cl] leak-strip {getattr(instance, 'instance_id', '?')}: {line}\n")

    cls._initialize_generic_pr_workspace = _initialize_generic_pr_workspace
    cls._smash_leakfree_patched = True


class PatchOnImport(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, target: str, patch_fn: Callable):
        self.target = target
        self.patch_fn = patch_fn
        self._inner = None

    def find_spec(self, fullname, path, target=None):
        if fullname != self.target:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        self._inner = spec.loader
        spec.loader = self
        return spec

    def create_module(self, spec):
        return self._inner.create_module(spec) if hasattr(self._inner, "create_module") else None

    def exec_module(self, module):
        self._inner.exec_module(module)
        self.patch_fn(module)


def register_patch(target: str, patch_fn: Callable) -> None:
    mod = sys.modules.get(target)
    if mod is not None:
        patch_fn(mod)
        return
    if not any(isinstance(f, PatchOnImport) and f.target == target for f in sys.meta_path):
        sys.meta_path.insert(0, PatchOnImport(target, patch_fn))


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "1") != "0"


def install_import_hook(target: str = TASK_MODULE, class_name: str = "CodebaseAdaptationTask") -> bool:
    """Install the agent-container leak strip (unless SMASH_CL_LEAK_STRIP=0)."""
    if not enabled():
        return False
    register_patch(target, lambda m: patch_task_class(getattr(m, class_name)))
    return True
