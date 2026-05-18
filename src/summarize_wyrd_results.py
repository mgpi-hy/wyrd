#!/usr/bin/env python3
"""Summarize Wyrd result artifacts.

Usage:
    python summarize_wyrd_results.py /path/to/summary.json
    python summarize_wyrd_results.py /path/to/result_dir

The script is dependency-free so it can run locally even when notebook packages
are not installed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping


Routing = Dict[str, List[float]]


def _normalize(xs: Iterable[float]) -> List[float]:
    vals = [float(x) + 1e-12 for x in xs]
    total = sum(vals)
    if total <= 0:
        return [1.0 / len(vals)] * len(vals)
    return [x / total for x in vals]


def _kl(p: List[float], q: List[float]) -> float:
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0 and qi > 0)


def _entropy(p: List[float]) -> float:
    return -sum(pi * math.log(pi) for pi in p if pi > 0)


def _mean(xs: Iterable[float]) -> float:
    vals = list(xs)
    return sum(vals) / len(vals) if vals else 0.0


def infer_grid_shape(n_cells: int, architecture: Mapping[str, object] | None) -> tuple[int, int]:
    if architecture:
        grid = architecture.get("grid")
        if isinstance(grid, str) and "x" in grid:
            left, right = grid.lower().split("x", 1)
            return int(left), int(right)
    side = int(math.sqrt(n_cells))
    if side * side == n_cells:
        return side, side
    return 1, n_cells


def topology_prior(rows: int, cols: int) -> List[float]:
    counts = []
    for r in range(rows):
        for c in range(cols):
            n = 1
            if r > 0:
                n += 1
            if r < rows - 1:
                n += 1
            if c > 0:
                n += 1
            if c < cols - 1:
                n += 1
            counts.append(n)
    return _normalize(counts)


def normalize_against_prior(routing: Routing, prior: List[float]) -> Routing:
    out: Routing = {}
    for domain, dist in routing.items():
        p = _normalize(dist)
        corrected = [pi / pri for pi, pri in zip(p, prior)]
        out[domain] = _normalize(corrected)
    return out


def specialization_scores(routing: Routing, rows: int, cols: int) -> Dict[str, float]:
    domains = list(routing)
    matrix = [_normalize(routing[d]) for d in domains]
    n_domains = len(domains)
    n_cells = len(matrix[0]) if matrix else 0

    pairwise = []
    for i in range(n_domains):
        for j in range(i + 1, n_domains):
            pairwise.append((_kl(matrix[i], matrix[j]) + _kl(matrix[j], matrix[i])) / 2)

    ownership_entropies = []
    for cell in range(n_cells):
        total = sum(row[cell] for row in matrix)
        if total <= 0:
            ownership_entropies.append(math.log(max(n_domains, 1)))
        else:
            ownership_entropies.append(_entropy([row[cell] / total for row in matrix]))

    max_domain_entropy = math.log(max(n_domains, 1)) or 1.0
    max_cell_entropy = math.log(max(n_cells, 1)) or 1.0
    center_idx = (rows // 2) * cols + (cols // 2) if rows * cols == n_cells else n_cells // 2

    return {
        "mean_symmetric_kl": _mean(pairwise),
        "cell_ownership": 1.0 - (_mean(ownership_entropies) / max_domain_entropy),
        "mean_route_entropy": _mean(_entropy(row) for row in matrix),
        "mean_route_entropy_frac": _mean(_entropy(row) for row in matrix) / max_cell_entropy,
        "mean_center_mass": _mean(row[center_idx] for row in matrix) if matrix else 0.0,
    }


def load_summary(path: Path) -> Mapping[str, object]:
    if path.is_dir():
        path = path / "summary.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt_scores(scores: Mapping[str, float]) -> str:
    keys = [
        "mean_symmetric_kl",
        "cell_ownership",
        "mean_center_mass",
        "mean_route_entropy_frac",
    ]
    return ", ".join(f"{k}={scores[k]:.4f}" for k in keys if k in scores)


def summarize(path: Path) -> str:
    summary = load_summary(path)
    routing = summary.get("final_routing")
    if not isinstance(routing, dict):
        raise ValueError(f"No final_routing found in {path}")

    n_cells = len(next(iter(routing.values())))
    rows, cols = infer_grid_shape(n_cells, summary.get("architecture"))
    prior = topology_prior(rows, cols)
    raw = specialization_scores(routing, rows, cols)
    normalized = specialization_scores(normalize_against_prior(routing, prior), rows, cols)

    lines = [
        f"# {path}",
        f"grid={rows}x{cols}",
        f"training={summary.get('training', {})}",
        f"final_ppl={json.dumps(summary.get('final_ppl', {}), sort_keys=True)}",
        f"raw: {fmt_scores(raw)}",
        f"topology_normalized: {fmt_scores(normalized)}",
        f"topology_prior={[round(x, 4) for x in prior]}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()

    for idx, path in enumerate(args.paths):
        if idx:
            print()
        print(summarize(path))


if __name__ == "__main__":
    main()
