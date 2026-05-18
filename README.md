# Wyrd

Adjacency-constrained routing architecture for transformer language models. Tokens route through a grid of transformer cells via learned per-cell routers constrained to local neighbors, with soft routing during training and temperature-annealed near-hard routing at inference.

This is the **public** subset of an active research project. Core code, canonical notebooks, and the working research summary are published here. Raw training data, run artifacts, and intermediate iteration notebooks are excluded — see [What's Not Here](#whats-not-here).

## Status

Working research project. The core 50M-parameter result (grid beats matched sequential baseline by ~3 PPL on wikitext-103 with only topology as the variable) is reproducible from the notebooks. The multi-domain extension is ongoing and produces seed-fragile specialization — see the *Loom Wobbles* post for current state.

## Key Findings (Pilot, 50M params, wikitext-103)

1. **Topology earns 3 PPL.** Soft-routed 3x3 grid of MHA+FFN cells (PPL 39.2) beats matched sequential 11-layer MHA+FFN stack (PPL 42.6). Same parameters, same data, same schedule, same cell design. Only variable: topology.

2. **Hard argmax routing collapses.** At batch 64, one cell received 54% of all traffic while three cells received zero. Hard routing trained from scratch loses 20–30 PPL to sequential baseline. Soft training is load-bearing because the router only receives gradient through the position distribution.

3. **Temperature annealing works (within limits).** Annealing tau from 1.0 to 0.05 over the second half of training preserves soft-routing quality (PPL 39.18). At tau < 0.02 the model collapses (PPL 3244).

4. **RWKV is unnecessary at this scale.** The earlier TriblockLayer cells (RWKV + MHA + FFN) train slower and perform no better than plain MHA + FFN cells. Topology, not cell design, is the load-bearing innovation.

5. **Multi-domain specialization is seed-fragile.** Three multidomain runs (code/law/math/prose) at 50M produced three different routing topologies. Per-domain perplexities are reasonable across all three but the cross-domain routing specialization is not stable across seeds.

For the narrative, see [The Wyrding Way](https://synestheizure.net/writings/research/wyrding-way) series, particularly Parts 3 (architecture wins) and 4 (multi-domain seed-fragility).

## Repository Structure

```
src/                          Core architecture and training code
├── model.py                  Triblock, Baseline, MultiHeadAttention, etc.
├── train.py                  Training loop
├── wyrd_cell.py              WyrdCell (looped sub-block, parallel architecture)
├── wyrd_grid.py              WyrdGridModel v1
├── wyrd_grid_v2.py           WyrdGridModel v2 (hard routing experiments)
├── eval_local.py             Evaluation utilities
├── compare.py                Comparison utilities
├── mathgen.py                Synthetic arithmetic dataset generator
├── char_tokenizer.py         Char-level tokenizer
└── summarize_wyrd_results.py Aggregation of run results

notebooks/                    Canonical experiment notebooks
├── baseline_51m.ipynb                       Sequential MHA stack baseline (PPL 42.6)
├── parallel_triblock_51m.ipynb              Parallel TriblockLayer comparison
├── wyrd_grid_51m.ipynb                      Main 3x3 soft-routed grid (PPL 39.2)
├── wyrd_grid_v2.ipynb                       v2 architecture
├── wyrd_anneal_51m.ipynb                    Temperature annealing tau 1.0->0.05
├── wyrd_multidomain_50m.ipynb               Multi-domain (code/law/math/prose)
├── wyrd_multidomain_baseline_50m.ipynb      Multi-domain baseline
└── wyrd_vs_baseline_generalization_eval.ipynb  Generalization eval

docs/
├── research-summary.md       Substantive writeup as of April 13, 2026
└── results-ledger.md         Current evidence state and next comparison targets

requirements.txt
LICENSE                       MIT
```

## What's Not Here

This repo intentionally excludes:

- **Training data** (`data/`) — large, regenerable from public sources (wikitext-103, codeparrot-clean-train, harvard-lil/cold-cases, open-web-math)
- **Raw run artifacts** (`runs/`) — large checkpoints and intermediate state
- **Iteration notebooks** — early `pick_*.ipynb` experiments, `text_10m_*`, intermediate `wyrd_v2_exp*` etc. These are covered narratively in *The Wyrding Way* Part 2 (Scenic Route)
- **Notebook-build pipelines** (`build_*.py`) — internal scripts that generate the canonical notebooks; the notebooks themselves are included
- **Old result JSONs** at the top level

The included notebooks are complete artifacts (with outputs) sufficient to verify the headline results. Researchers wanting the full pre-cleanup state can contact the author.

## Companion Materials

- **Series writeup:** *The Wyrding Way* — synestheizure.net/writings/research/wyrding-way
  - Part 3: *The Grid Speaks* — the architecture wins on wikitext
  - Part 4: *The Loom Wobbles* — the multidomain seed-fragility findings
- **Refusal Cartography** (related project on refusal-circuit geometry): github.com/mgpi-hy/refusal-cartography-public

## Author

Jess Hunt-Yates · synestheizure.net

## License

MIT (see [LICENSE](LICENSE))
