# Wyrd Grid: Research Summary — April 13, 2026

## What Wyrd Is

A novel neural network architecture where transformer layers are arranged in a 3x3 grid instead of a sequential stack. Tokens route through the grid via learned adjacency-constrained paths — each hop, a token moves to an adjacent cell (up/down/left/right/loop). The routing is learned end-to-end alongside the language modeling objective.

No prior art exists for this topology in language models. MoE routes tokens to independent experts; Wyrd routes tokens through a connected graph where the path itself carries information.

## What We Tested Tonight

Seven experiments at 50M params on wikitext-103 (~102M tokens), plus architecture for a 1B multi-domain scale-up.

### The Experiments

| Experiment | Cell Type | Routing | Batch | LR | PPL |
|-----------|-----------|---------|-------|-----|-----|
| MHA Soft Grid | MHA+FFN | Soft (all cells) | 32 | 6e-4 | **39.2** |
| Annealed Grid (tau 1.0→0.05) | MHA+FFN | Soft→near-hard | 32 | 6e-4 | **39.2** |
| v1 Triblock Grid (prior work) | RWKV+MHA+FFN | Soft | 8 | 3e-4 | 42.0 |
| MHA Soft Baseline (sequential) | MHA+FFN | None | 32 | 6e-4 | 42.6 |
| v1 Triblock Baseline (prior) | RWKV+MHA+FFN | None | 8 | 3e-4 | 44.9 |
| MHA Baseline (batch=64) | MHA+FFN | None | 64 | 3e-4 | 44.4 |
| MHA Hard Grid | MHA+FFN | Hard (argmax) | 64 | 3e-4 | 65.3 |
| MHA Hard Grid | MHA+FFN | Hard (argmax) | 8 | 3e-4 | 84.5 |

### Three Core Findings

**1. Soft routing is essential; hard routing is dead.**

Hard (argmax) routing lost to the sequential baseline by 20-30 PPL in every configuration tested. The routers collapsed — at batch=64, one cell received 54% of all traffic while three cells received 0%. The routers only got gradient from an auxiliary z-loss, not from the language modeling objective. This was insufficient signal for learning useful routes.

Soft routing, where all cells with nonzero position probability run each hop, beat the baseline by 3.4 PPL (39.2 vs 42.6). The gradient flows through the position distribution to both the cell parameters and the router parameters. This is load-bearing, not optional.

**2. RWKV is unnecessary; MHA-only cells are sufficient.**

The prior v1 result used TriblockLayer cells (RWKV-6 → MHA → FFN), a hybrid sequential-attention architecture. We replaced these with plain MHA+FFN blocks (standard transformer layers). The MHA-only soft grid (PPL 39.2) beat the Triblock soft grid (PPL 42.0).

Caveat: the comparison isn't perfectly clean (different D: 480 vs 416, different batch: 32 vs 8). But the MHA-only baseline also matched the Triblock baseline (42.6 vs 44.9), suggesting the extra D compensates for dropping RWKV. At minimum, RWKV is not contributing enough to justify its compute and memory overhead.

**3. The grid topology is the real innovation.**

Same MHA+FFN cells stacked sequentially (11 layers): PPL 42.6. Same cells arranged in a 3x3 grid with soft routing (9 cells + prelude + coda = 11 blocks): PPL 39.2. The routing structure earns 3.4 PPL over sequential stacking with identical components and matched parameters.

### Temperature Annealing Works

We trained a soft grid that anneals from tau=1.0 (full soft) to tau=0.05 (near-hard) over the second half of training. Final PPL: 39.18 — identical to the pure soft run.

Post-training evaluation at different temperatures:
- tau=1.00: PPL 52.7 (worse — model optimized for sharp distributions)
- tau=0.10: PPL 40.1
- tau=0.05: PPL 39.2 (trained temperature)
- tau=0.02: PPL 3244 (cliff — routing collapses)

The model learns stable routes during soft training that survive hardening to tau=0.05. Below that, a cliff. The practical inference point is tau=0.05, where the top cell gets ~90%+ weight and most cells are pruned by threshold, giving near-hard-routing speed with soft-routing quality.

### Hard Routing Failure Analysis

Cell visit distributions under hard routing:
- Batch=64: `[12%, 25%, 0%, 2%, 7%, 0%, 0%, 0%, 54%]`
- Batch=8:  `[26%, 5%, 26%, 2%, 35%, 4%, 0%, 0%, 1%]`

3-4 cells dead in both cases. Routing entropy far below maximum. The loss-free bias correction (DeepSeek-V3 style) couldn't compensate for the lack of gradient signal. Hop sweep showed the model learned fixed depth (best at trained hop count of 6, worse at both fewer and more) — no adaptive depth.

## Architecture Details

### Grid Structure
- 3x3 grid of 9 unique MHA+FFN cells
- Prelude cell (before grid) and Coda cell (after grid) = 11 total blocks
- Adjacency: each cell connects to up/down/left/right neighbors + self-loop
- Center cell has 4 neighbors, corners have 2, edges have 3

### Routing Mechanism (Soft)
- Entry router: learned softmax over all 9 cells (where does the token start?)
- Per-cell routers: ReLU-gated weights over valid adjacent actions
- Position distribution: (B, 9) probability of being at each cell, evolves per hop
- All cells with nonzero probability run each hop; outputs weighted by effective weight
- Input injection: prelude output re-added each hop (Huginn pattern, stabilizes training)
- Loss-free bias correction: nudges routing toward topology-proportional utilization
- Router z-loss: prevents logit explosion

### Key Implementation Detail
Soft routing runs cells on the full batch and weights outputs by position probability. This is expensive (up to 9 cells × 5 targets × batch per hop) but provides full gradient flow. A gather-scatter pattern (cat → argsort → index) maintains autograd safety — naive in-place assignment (`x_new[mask] = cell_out`) breaks the computation graph.

## Scaling Plan

### Top-K Annealing with Batch Scaling
Instead of temperature annealing (which has a cliff), use explicit top-k masking:

| Phase | Training % | Active cells (k) | Batch size | Compute/step |
|-------|-----------|-------------------|------------|-------------|
| Soft  | 0-40%     | 9                 | 128        | High        |
| Semi  | 40-70%    | 5                 | 128        | Medium      |
| Semi  | 70-90%    | 3                 | 256        | Low         |
| Hard  | 90-100%   | 1                 | 512        | Minimal     |

Batch size scales inversely with compute per step. Total token throughput increases as training progresses. Gradient checkpointing at the cell level keeps VRAM manageable.

### Multi-Domain Experiment (Next)
- 1B params (D=2816, 44 heads, 11 MHA blocks)
- 20B tokens (Chinchilla-optimal)
- 4 domains: code, law, math, prose (5B each)
- Per-domain evaluation and routing visualization
- Jensen-Shannon divergence between domain routing distributions
- Target: Vast.ai H200, ~$170, ~3 days

### The Paper Result We're Looking For
If different domains route through different cells — code through cells 2→5→8 while law routes through 0→3→6 — then the grid has learned content-dependent processing pipelines from the data alone. The adjacency constraints force tokens through specific topological paths, and the routing mechanism learns to match content type to path. No explicit domain labels in training; the routing emerges.

## What We Built Tonight

Files in `~/.claude/workspace/projects/triblock/`:

| File | Purpose |
|------|---------|
| `wyrd_grid_v2.py` | MHA-only grid, hard routing (standalone module) |
| `build_wyrd_v2_nb.py` | Notebook: hard grid + baseline, batch=64 |
| `build_exp2_soft.py` | Notebook: soft grid + baseline, batch=32 |
| `build_exp3_batch8.py` | Notebook: hard grid + baseline, batch=8 |
| `build_temp_anneal.py` | Notebook: temperature annealing experiment |
| `build_parallel_triblock.py` | Notebook: parallel RWKV+MHA (not yet run) |
| `build_wyrd_scale.py` | Notebook: 1B multi-domain scale-up |

Results in `~/Downloads/`:
- `wyrd_v2_results.json` — hard routing batch=64 (grid 65.3, baseline 44.4)
- `wyrd_v2_results (1).json` — hard routing batch=8 (grid 84.5, baseline 55.5)
- `wyrd_v2_soft_results.json` — soft routing batch=32 (grid 39.2, baseline 42.6)
- `wyrd_anneal_results.json` — temperature annealing (grid 39.2, tau sweep)

## Open Questions

1. Does the grid advantage scale? (50M → 1B)
2. Does content-dependent routing emerge on diverse data?
3. Is top-k annealing smoother than temperature annealing? (avoids the tau=0.02 cliff)
4. Does the parallel Triblock (RWKV+MHA simultaneous) help? (notebook built, not run)
5. What does the Web of Wyrd topology (17 cells, diamond layout) add over 3x3?
6. Can a custom Triton kernel eliminate the Python routing loop bottleneck?
