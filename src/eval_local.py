"""
Local CPU evaluation of saved .pt model checkpoints.

Runs accuracy eval across difficulties 1-50 without needing a GPU.
Loads models from Downloads directory.

Usage:
    python eval_local.py model_pick_swiglu_10m.pt --model pick
    python eval_local.py model_rwkv_channel_10m.pt --model rwkv_channel
    python eval_local.py model_onepull_10m.pt --model onepull
    python eval_local.py model_onepull_10m.pt --model onepull_channel
"""

import argparse
import json
import time
from pathlib import Path

import torch

from model import (
    Triblock, BaselineTransformer, OnePull, TriblockConfig,
)
from char_tokenizer import CharTokenizer
from mathgen import generate_dataset


# Default 10M config
DEFAULT_CONFIG = dict(
    vocab_size=82, hidden_dim=320, n_layers=6,
    rwkv_n_heads=10, rwkv_head_size=32, mha_n_heads=10,
    rwkv_lora_rank=32, rwkv_decay_lora_rank=64,
    ffn_mult=2.0, max_seq_len=512,
)

MODEL_FACTORIES = {
    "pick": lambda cfg: Triblock(TriblockConfig(**{**DEFAULT_CONFIG, **cfg, "ffn_type": "swiglu"})),
    "pick_channel": lambda cfg: Triblock(TriblockConfig(**{**DEFAULT_CONFIG, **cfg, "ffn_type": "rwkv_channel"})),
    "pick_hybrid": lambda cfg: Triblock(TriblockConfig(**{**DEFAULT_CONFIG, **cfg, "ffn_type": "hybrid"})),
    "onepull": lambda cfg: OnePull(TriblockConfig(**{**DEFAULT_CONFIG, **cfg, "ffn_type": "swiglu"})),
    "onepull_channel": lambda cfg: OnePull(TriblockConfig(**{**DEFAULT_CONFIG, **cfg, "ffn_type": "rwkv_channel"})),
    "baseline": lambda cfg: BaselineTransformer(
        TriblockConfig(**{**DEFAULT_CONFIG, **cfg}),
        n_layers=cfg.get("baseline_layers", 9),
    ),
}

# RWKV-Only needs special handling (defined inline like the notebooks do)
def make_rwkv_only(cfg_overrides):
    import torch.nn as nn
    from model import RWKV6TimeMixing, RWKV6ChannelMixing, SwiGLUFFN, make_ffn

    cfg = TriblockConfig(**{**DEFAULT_CONFIG, **cfg_overrides})

    class RWKVOnlyLayer(nn.Module):
        def __init__(self, config):
            super().__init__()
            D = config.hidden_dim
            self.ln_rwkv = nn.LayerNorm(D)
            self.rwkv = RWKV6TimeMixing(config)
            self.ln_ffn = nn.LayerNorm(D)
            self.ffn = make_ffn(config)

        def forward(self, x, rwkv_state=None):
            rwkv_out, rwkv_state = self.rwkv(self.ln_rwkv(x), rwkv_state)
            x = x + rwkv_out
            x = x + self.ffn(self.ln_ffn(x))
            return x, rwkv_state

    class RWKVOnlyModel(nn.Module):
        def __init__(self, config, n_layers=None):
            super().__init__()
            self.config = config
            self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
            self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_dim)
            self.drop = nn.Dropout(config.dropout)
            self.n_layers = n_layers or config.n_layers
            self.layers = nn.ModuleList([RWKVOnlyLayer(config) for _ in range(self.n_layers)])
            self.ln_f = nn.LayerNorm(config.hidden_dim)
            self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
            self.tok_emb.weight = self.lm_head.weight

        def forward(self, idx, targets=None):
            B, T = idx.shape
            pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
            x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
            for layer in self.layers:
                x, _ = layer(x)
            x = self.ln_f(x)
            logits = self.lm_head(x)
            loss = None
            if targets is not None:
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

    return RWKVOnlyModel(cfg, n_layers=cfg_overrides.get("rwkv_layers", 8))


MODEL_FACTORIES["rwkv_only"] = lambda cfg: make_rwkv_only({**cfg, "ffn_type": "swiglu"})
MODEL_FACTORIES["rwkv_channel"] = lambda cfg: make_rwkv_only({**cfg, "ffn_type": "rwkv_channel"})


@torch.no_grad()
def evaluate_accuracy(model, problems, tok, max_problems=200, max_seq_len=512):
    model.eval()
    correct = 0
    total = 0
    answer_prefix = tok.encode("Answer: ")

    for prob in problems[:max_problems]:
        tokens = tok.encode(prob)
        ans_start = None
        for i in range(len(tokens) - len(answer_prefix) + 1):
            if tokens[i:i + len(answer_prefix)] == answer_prefix:
                ans_start = i + len(answer_prefix)
                break
        if ans_start is None:
            continue

        ground_truth = tokens[ans_start:]
        if not ground_truth:
            continue

        full_seq = [tok.bos_id] + tokens
        input_ids = torch.tensor([full_seq], dtype=torch.long)
        if input_ids.shape[1] > max_seq_len:
            continue

        logits, _ = model(input_ids)

        all_correct = True
        for j, gt_tok in enumerate(ground_truth):
            pred_pos = ans_start + j
            if pred_pos >= logits.shape[1]:
                all_correct = False
                break
            if logits[0, pred_pos, :].argmax().item() != gt_tok:
                all_correct = False
                break

        if all_correct:
            correct += 1
        total += 1

    return correct / total if total > 0 else 0.0


def main():
    p = argparse.ArgumentParser(description="Local CPU eval of Pick/RWKV/OnePull models")
    p.add_argument("checkpoint", type=str, help="Path to .pt checkpoint")
    p.add_argument("--model", type=str, required=True,
                   choices=list(MODEL_FACTORIES.keys()),
                   help="Model type")
    p.add_argument("--max_diff", type=int, default=50)
    p.add_argument("--min_diff", type=int, default=1)
    p.add_argument("--n_problems", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, default=None, help="Output JSON path")
    p.add_argument("--rwkv_layers", type=int, default=8)
    p.add_argument("--baseline_layers", type=int, default=9)
    args = p.parse_args()

    tok = CharTokenizer.build_default()

    cfg_overrides = {
        "rwkv_layers": args.rwkv_layers,
        "baseline_layers": args.baseline_layers,
    }
    model = MODEL_FACTORIES[args.model](cfg_overrides)
    n_params = sum(p_.numel() for p_ in model.parameters())
    print(f"Model: {args.model}, params: {n_params:,}")

    print(f"Loading {args.checkpoint}...")
    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    results = {}
    print(f"\nEvaluating difficulties {args.min_diff}-{args.max_diff}...")
    print(f"{'Diff':>5} {'Acc':>8} {'Time':>6}")
    print("-" * 22)

    for d in range(args.min_diff, args.max_diff + 1):
        test = generate_dataset(args.n_problems, d, args.seed + 100 + d)
        t0 = time.time()
        acc = evaluate_accuracy(model, test, tok, max_problems=args.n_problems)
        dt = time.time() - t0
        results[d] = acc
        print(f"{d:>5} {acc:>7.1%} {dt:>5.0f}s")
        if acc < 0.05:
            print("  (stopping - below 5%)")
            break

    if args.output:
        out = {
            "model": args.model,
            "checkpoint": args.checkpoint,
            "params": n_params,
            "extended_accuracy": {str(k): v for k, v in results.items()},
        }
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
