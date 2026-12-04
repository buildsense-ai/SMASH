# SMASH $\mathcal{M}_0$ Single-Agent Active Recall on BEAM-100K

Pre-registered evaluation of SMASH's **$0 write-time lossless $\mathcal{M}_0$ session store** paired with **single-agent active recall** (`search_memory`, `scan_timeline`, `read_turns`) and an **evidence-first response contract** on `Mohammadta/BEAM` (`100K` split, 20 conversations × 20 probes = 400 probes).

- **Protocol & Pre-Registration:** [`PREREGISTRATION.md`](PREREGISTRATION.md), [`freeze.json`](freeze.json)
- **Implementation & Unit Tests:** [`beam_sota.py`](beam_sota.py), [`test_beam_sota.py`](test_beam_sota.py)
- **Reports:** [`reports/dev.json`](reports/dev.json) (`conv 1..10`, $n=200$), [`reports/confirm.json`](reports/confirm.json) (untouched one-pass held-out `conv 11..20`, $n=200$, plus full 400-probe aggregate)

## Reproduce

```bash
# Unit tests (0 API calls)
python3 -I -m unittest discover -s experiments/beam-sota -v

# Dev validation (conv 1..10) & gated one-pass held-out confirmation (conv 11..20)
python3 -I experiments/beam-sota/beam_sota.py dev
python3 -I experiments/beam-sota/beam_sota.py confirm
```
