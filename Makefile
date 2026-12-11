.PHONY: help check go verify test formal pdf

PYTHON ?= python3

help: ## Show available offline verification and build targets
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z0-9_-]+:.*##/ {printf "  %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

check: go verify test ## Run all offline Go tests, manuscript/provenance verifiers, and Python unit suites

go: ## Vet and test all Go modules (core, pgstore, catslog-graph)
	cd core && go vet ./... && go test ./...
	cd pgstore && go vet ./... && go test ./...
	cd experiments/beam-unified/cmd/catslog-graph && go vet ./... && go test ./...

verify: ## Run all $0 offline manuscript, per-item recompute, lifecycle, and provenance verifiers
	$(PYTHON) -I paper/reproducibility/verify_v2_paper_numbers.py
	$(PYTHON) -I paper/reproducibility/verify_per_item_recompute.py
	$(PYTHON) -I paper/reproducibility/verify_closed_loop_mechanisms.py
	$(PYTHON) -I paper/reproducibility/verify_paper_numbers.py
	$(PYTHON) -I reproduce/selfcheck.py
	$(PYTHON) -I -W error reproduce/guard_parity.py

test: ## Run all $0 offline experiment unit test suites
	$(PYTHON) -I experiments/slot-edges/test_slot_index.py
	$(PYTHON) -I experiments/slot-edges/test_heldout_slot.py
	$(PYTHON) -I experiments/slot-edges/test_alias_remedy.py
	$(PYTHON) -I experiments/live-replanning/test_live_replan.py
	$(PYTHON) -m unittest experiments/beam-unified/test_unified.py
	$(PYTHON) -I experiments/beam-unified/run_independent_det_ablation.py dry-check
	$(PYTHON) -m unittest experiments/beam-watchdog/test_watchdog.py
	$(PYTHON) -m unittest discover -s experiments/beam-10m -p "test_*.py"
	$(PYTHON) -m unittest discover -s experiments/compacted-hypergraph -p "test_*.py"
	$(PYTHON) -I experiments/appworld-contrastive-tc417/test_contrastive_tc417.py
	$(PYTHON) -m unittest discover -s experiments/external-invalidation -p "test_*.py"
	$(PYTHON) -m unittest experiments/cl-bench/test_smash_cl.py
	$(PYTHON) -I experiments/cl-bench/test_cl_remedy.py
	$(PYTHON) -m unittest experiments/appworld-stage2/test_glm_cross_family.py
	$(PYTHON) -m unittest discover -s paper/reproducibility -p "test_per_item_recompute.py"

formal: ## Build zero-sorry Lean 4 proofs and run 3,240/3,240 guard & 520/520 3-way closure parity
	cd formal && lake build && lake test
	$(PYTHON) -I formal/verify_guard_parity.py
	$(PYTHON) -I formal/verify_closure_parity.py

pdf: ## Compile English (pdflatex) and Chinese (xelatex) manuscripts cleanly
	cd paper && pdflatex -interaction=nonstopmode smash && bibtex smash && pdflatex -interaction=nonstopmode smash && pdflatex -interaction=nonstopmode smash
	cd paper && xelatex -interaction=nonstopmode smash_zh && bibtex smash_zh && xelatex -interaction=nonstopmode smash_zh && xelatex -interaction=nonstopmode smash_zh
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out
