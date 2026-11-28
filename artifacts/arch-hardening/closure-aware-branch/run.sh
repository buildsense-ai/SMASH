#!/usr/bin/env bash
# Reproduces report.json against a local PostgreSQL. Never point at a shared DB.
#   acceptance-artifacts/arch-hardening/closure-aware-branch/run.sh [e2e|regress|all]
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
OUT="$PWD/acceptance-artifacts/arch-hardening/closure-aware-branch"
PGUSER="${PGUSER:-$(whoami)}"; PGHOST="${PGHOST:-localhost}"; PGPORT="${PGPORT:-5432}"
DB=pledgemem_closure_branch_test
DSN="postgres://$PGUSER@$PGHOST:$PGPORT/$DB?sslmode=disable"
mkdir -p "$OUT/logs"
recreate_db() { psql -h "$PGHOST" -p "$PGPORT" -q -d postgres -c "DROP DATABASE IF EXISTS $DB WITH (FORCE)" -c "CREATE DATABASE $DB"; }
e2e() { # Pre-fix (row_level_only) vs post-fix (closure_aware) arms in one run; twice for repeatability.
  recreate_db
  PLEDGEMEM_PG_TEST_DSN="$DSN" PLEDGEMEM_CLOSURE_BRANCH_REPORT="$OUT/report.json" \
    go test ./internal/httpapi -run '^TestBranchClosureAwareProvenanceGatePG$' -count=1 -v 2>&1 | tee "$OUT/logs/e2e.log"
  PLEDGEMEM_PG_TEST_DSN="$DSN" PLEDGEMEM_CLOSURE_BRANCH_REPORT="$OUT/logs/report.repeat.json" \
    go test ./internal/httpapi -run '^TestBranchClosureAwareProvenanceGatePG$' -count=1 >/dev/null
  cmp "$OUT/report.json" "$OUT/logs/report.repeat.json" && echo "report.json byte-identical across runs"
}
regress() { # Existing Branch / AgentKnowledge / AgentMemory PG suites + non-PG packages.
  recreate_db
  PLEDGEMEM_PG_TEST_DSN="$DSN" go test ./internal/httpapi -run 'Branch|AgentKnowledge|AgentMemory' -count=1 -v >"$OUT/logs/regress-httpapi.log" 2>&1
  PLEDGEMEM_PG_TEST_DSN="$DSN" go test ./internal/service -run 'Branch|AgentKnowledge|AgentMemory|Graph|SourceMemoryProjection|ContractEval' -count=1 -v >"$OUT/logs/regress-service.log" 2>&1
  PLEDGEMEM_PG_TEST_DSN="$DSN" go test ./internal/store -run 'AgentKnowledge|SessionGraphSegment|MemoryNote|Branch|Projection' -count=1 -v >"$OUT/logs/regress-store.log" 2>&1
  PLEDGEMEM_PG_TEST_DSN="$DSN" go test ./internal/runtime -run 'Branch' -count=1 -v >"$OUT/logs/regress-runtime.log" 2>&1
  go test ./internal/runtime ./internal/service ./internal/httpapi ./internal/store ./internal/knowledge -count=1 >"$OUT/logs/regress-nonpg.log" 2>&1
  for f in "$OUT"/logs/regress-*.log; do echo "$(basename "$f"): pass=$(grep -c -- '--- PASS' "$f" || true) fail=$(grep -c -- '--- FAIL' "$f" || true)"; done
}
case "${1:-all}" in
  e2e) e2e ;; regress) regress ;; all) e2e; regress ;;
  *) echo "usage: $0 [e2e|regress|all]" >&2; exit 2 ;;
esac
