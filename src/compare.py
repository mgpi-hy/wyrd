"""
Run all three model variants and compare results.

Usage:
    python compare.py                        # full comparison on math data
    python compare.py --tiny                 # quick smoke test
    python compare.py --data_source text     # compare on wikitext-103
"""

import subprocess
import sys
import json
from pathlib import Path


VARIANTS = [
    {"name": "pick_swiglu", "args": ["--model", "pick", "--ffn_type", "swiglu"]},
    {"name": "pick_rwkv_channel", "args": ["--model", "pick", "--ffn_type", "rwkv_channel"]},
    {"name": "onepull", "args": ["--model", "onepull"]},
    {"name": "baseline", "args": ["--model", "baseline"]},
]


def run_variant(variant, extra_args):
    print(f"\n{'='*60}")
    print(f"  Running: {variant['name']}")
    print(f"{'='*60}\n")
    cmd = [sys.executable, "train.py"] + variant["args"] + extra_args
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    return result.returncode == 0


def get_param_count(run_dir):
    """Load the saved model and count actual parameters, falling back to config estimate."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.json"

    if not config_path.exists():
        return "?"

    with open(config_path) as f:
        cfg = json.load(f)

    try:
        parent = str(Path(__file__).parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        from model import Triblock, BaselineTransformer, OnePull, TriblockConfig

        tc = TriblockConfig(**{k: v for k, v in cfg.items() if k in TriblockConfig.__dataclass_fields__})

        name = run_dir.name
        if name.startswith("baseline"):
            try:
                parts = name.split("_")
                n_layers = int([p.rstrip("L") for p in parts if p.endswith("L")][0])
            except (ValueError, IndexError):
                n_layers = None
            m = BaselineTransformer(tc, n_layers=n_layers)
        elif name.startswith("onepull"):
            m = OnePull(tc)
        else:
            m = Triblock(tc)

        total = sum(p.numel() for p in m.parameters())
        return f"{total:,}"
    except Exception:
        return f"~{cfg.get('hidden_dim', '?')}d x {cfg.get('n_layers', '?')}L"


def summarize(out_dir="runs"):
    import math
    out_dir = Path(out_dir)
    print(f"\n{'='*60}")
    print(f"  Results Summary")
    print(f"{'='*60}\n")
    print(f"{'Model':<35} {'Params':>14} {'Final Val Loss':>15} {'PPL':>10}")
    print("-" * 77)

    for d in sorted(out_dir.iterdir()):
        if not d.is_dir():
            continue
        log_path = d / "log.json"
        if not log_path.exists():
            continue

        with open(log_path) as f:
            log = json.load(f)

        val_losses = [e for e in log if "val_loss" in e]
        if not val_losses:
            continue
        final = val_losses[-1]

        params = get_param_count(d)
        ppl = math.exp(final["val_loss"])
        print(f"{d.name:<35} {params:>14} {final['val_loss']:>15.4f} {ppl:>10.2f}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--summary_only", action="store_true")
    p.add_argument("--data_source", choices=["math", "text"], default="math")
    args, extra = p.parse_known_args()

    if args.summary_only:
        summarize()
        sys.exit(0)

    extra_args = extra + ["--data_source", args.data_source]
    if args.tiny:
        extra_args.append("--tiny")

    n_failed = 0
    for variant in VARIANTS:
        success = run_variant(variant, extra_args)
        if not success:
            print(f"FAILED: {variant['name']}")
            n_failed += 1

    summarize()

    if n_failed > 0:
        print(f"\n{n_failed} variant(s) failed.")
        sys.exit(1)
