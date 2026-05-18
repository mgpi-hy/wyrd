"""
Training script for Pick and baseline models.

A Pick is a three-sublayer transformer block (RWKV-6 → MHA → FFN),
named after picks in a loom. NanoGPT-style: minimal, readable, single-file.

Supports two data sources:
  - math: synthetic arithmetic with character-level tokenizer (best for arch comparison)
  - text: wikitext-103 with GPT-2 tokenizer (general language modeling)

Usage:
    python train.py --data_source math                # pick on synthetic math
    python train.py --data_source math --model baseline  # baseline comparison
    python train.py --data_source text                # pick on wikitext-103
    python train.py --tiny                            # quick smoke test
"""

import os
import time
import math
import argparse
import json
from pathlib import Path
from dataclasses import asdict

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import Triblock, BaselineTransformer, OnePull, TriblockConfig
from wyrd_cell import WyrdLoop, WyrdCellConfig
from wyrd_grid import WyrdGridModel, WyrdGridConfig
from mathgen import generate_dataset
from char_tokenizer import CharTokenizer


# ---------------------------------------------------------------------------
# Dataset: tokenized text chunks
# ---------------------------------------------------------------------------

class TextDataset(Dataset):
    """Tokenized text dataset (loaded into RAM)."""

    def __init__(self, data_path: str, seq_len: int):
        self.data = torch.load(data_path, weights_only=True)
        self.seq_len = seq_len

    def __len__(self):
        return (len(self.data) - 1) // self.seq_len

    def __getitem__(self, idx):
        start = idx * self.seq_len
        x = self.data[start : start + self.seq_len].long()
        y = self.data[start + 1 : start + self.seq_len + 1].long()
        return x, y


# ---------------------------------------------------------------------------
# Data preparation (downloads + tokenizes on first run)
# ---------------------------------------------------------------------------

def prepare_math_data(data_dir: str, seq_len: int, n_train: int = 50000,
                      n_val: int = 5000, difficulty: int = 3, seed: int = 42):
    """Generate synthetic math data with character-level tokenizer.

    Returns paths to train/val .pt files and the vocab_size.
    """
    data_dir = Path(data_dir) / "math"
    data_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "train.pt"
    val_path = data_dir / "val.pt"
    tok_path = data_dir / "tokenizer.json"

    if train_path.exists() and val_path.exists():
        tok = CharTokenizer.load(str(tok_path)) if tok_path.exists() else CharTokenizer.build_default()
        print(f"Using cached math data from {data_dir} (vocab_size={tok.vocab_size})")
        return str(train_path), str(val_path), tok.vocab_size

    print(f"Generating synthetic math data (difficulty={difficulty})...")
    tok = CharTokenizer.build_default()
    tok.save(str(tok_path))

    def tokenize_problems(problems):
        all_tokens = []
        for prob in problems:
            tokens = [tok.bos_id] + tok.encode(prob) + [tok.eos_id]
            all_tokens.extend(tokens)
        return torch.tensor(all_tokens, dtype=torch.int32)

    train_problems = generate_dataset(n_train, difficulty, seed)
    val_problems = generate_dataset(n_val, difficulty, seed + 1)

    train_data = tokenize_problems(train_problems)
    val_data = tokenize_problems(val_problems)

    torch.save(train_data, train_path)
    torch.save(val_data, val_path)
    print(f"Math data: {len(train_data):,} train tokens, {len(val_data):,} val tokens")
    print(f"Vocab size: {tok.vocab_size}, tokenizer saved to {tok_path}")

    return str(train_path), str(val_path), tok.vocab_size


def prepare_text_data(data_dir: str, seq_len: int, max_tokens: int = None):
    """Download and tokenize wikitext-103. Returns paths to train/val splits and vocab_size."""
    data_dir = Path(data_dir) / "text"
    data_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "train.pt"
    val_path = data_dir / "val.pt"

    if train_path.exists() and val_path.exists():
        print(f"Using cached text data from {data_dir}")
        return str(train_path), str(val_path), 50257

    print("Preparing text data (first run only)...")

    try:
        from datasets import load_dataset
        import tiktoken
    except ImportError:
        print("Install required packages: pip install datasets tiktoken")
        raise

    enc = tiktoken.get_encoding("gpt2")

    print("Downloading wikitext-103...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")

    print("Tokenizing...")
    all_tokens = []
    for example in ds:
        text = example["text"]
        if text.strip():
            tokens = enc.encode_ordinary(text)
            all_tokens.extend(tokens)
            if max_tokens and len(all_tokens) >= max_tokens:
                all_tokens = all_tokens[:max_tokens]
                break

    all_tokens = torch.tensor(all_tokens, dtype=torch.int32)
    print(f"Total tokens: {len(all_tokens):,}")

    n_val = max(len(all_tokens) // 20, seq_len * 100)
    train_data = all_tokens[:-n_val]
    val_data = all_tokens[-n_val:]

    torch.save(train_data, train_path)
    torch.save(val_data, val_path)
    print(f"Saved: {train_path} ({len(train_data):,} tokens), {val_path} ({len(val_data):,} tokens)")

    return str(train_path), str(val_path), 50257


# ---------------------------------------------------------------------------
# Learning rate schedule (cosine with warmup)
# ---------------------------------------------------------------------------

def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, val_loader, device, max_batches=50):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for x, y in val_loader:
        if n_batches >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        total_loss += loss.item()
        n_batches += 1
    model.train()
    if n_batches == 0:
        print("WARNING: evaluate() found no batches; val set is empty. Returning inf.")
        return float('inf')
    return total_loss / n_batches


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Data first (determines vocab_size)
    data_source = args.data_source
    if args.tiny:
        seq_len = 512
        if data_source == "math":
            train_path, val_path, vocab_size = prepare_math_data(
                args.data_dir, seq_len, n_train=5000, n_val=500,
                difficulty=args.difficulty, seed=42)
        else:
            train_path, val_path, vocab_size = prepare_text_data(
                args.data_dir, seq_len, max_tokens=500000)
    else:
        seq_len = args.seq_len
        if data_source == "math":
            train_path, val_path, vocab_size = prepare_math_data(
                args.data_dir, seq_len, n_train=args.math_n_train,
                n_val=args.math_n_val, difficulty=args.difficulty, seed=42)
        else:
            train_path, val_path, vocab_size = prepare_text_data(
                args.data_dir, seq_len, max_tokens=args.max_tokens)

    # Config
    if args.tiny:
        config = TriblockConfig(
            vocab_size=vocab_size,
            hidden_dim=256, n_layers=4, rwkv_n_heads=4, rwkv_head_size=64,
            mha_n_heads=4, ffn_mult=1.5, max_seq_len=512, ffn_type=args.ffn_type,
        )
        max_steps = 1000
        batch_size = 8
        eval_interval = 100
        max_lr = 3e-4
    else:
        config = TriblockConfig(
            vocab_size=vocab_size,
            hidden_dim=args.hidden_dim, n_layers=args.n_layers,
            rwkv_n_heads=args.rwkv_n_heads, rwkv_head_size=args.rwkv_head_size,
            mha_n_heads=args.mha_n_heads, ffn_mult=args.ffn_mult,
            max_seq_len=args.seq_len, ffn_type=args.ffn_type,
        )
        max_steps = args.max_steps
        batch_size = args.batch_size
        eval_interval = args.eval_interval
        max_lr = args.lr

    # Model
    if args.model == "pick":
        model = Triblock(config).to(device)
        model_name = f"pick_{config.ffn_type}"
    elif args.model == "onepull":
        model = OnePull(config).to(device)
        model_name = "onepull"
    elif args.model == "wyrd":
        # GQA: n_kv_heads must divide n_mha_heads; fall back to full MHA if not
        n_kv = args.mha_n_kv_heads
        if config.mha_n_heads % n_kv != 0:
            n_kv = config.mha_n_heads
        wyrd_config = WyrdCellConfig(
            hidden_dim=config.hidden_dim,
            rwkv_n_heads=config.rwkv_n_heads,
            rwkv_head_size=config.rwkv_head_size,
            mha_n_heads=config.mha_n_heads,
            mha_n_kv_heads=n_kv,
            n_state_tokens=args.n_state_tokens,
            max_kv_cache_len=args.max_kv_cache_len,
            n_loops=args.n_loops,
            vocab_size=vocab_size,
            max_seq_len=seq_len,
            dropout=config.dropout,
        )
        model = WyrdLoop(wyrd_config).to(device)
        model_name = f"wyrd_{args.n_loops}loop"
    elif args.model == "wyrd_grid":
        grid_config = WyrdGridConfig(
            hidden_dim=config.hidden_dim,
            rwkv_n_heads=config.rwkv_n_heads,
            rwkv_head_size=config.rwkv_head_size,
            mha_n_heads=config.mha_n_heads,
            ffn_mult=config.ffn_mult,
            vocab_size=vocab_size,
            max_seq_len=seq_len,
            dropout=config.dropout,
            n_hops=args.n_hops,
        )
        model = WyrdGridModel(grid_config).to(device)
        model_name = f"wyrd_grid_{args.n_hops}hop"
    else:
        baseline_layers = args.baseline_layers or config.n_layers + 3
        model = BaselineTransformer(config, n_layers=baseline_layers).to(device)
        model_name = f"baseline_{baseline_layers}L"

    # Append data source to run name
    model_name = f"{model_name}_{data_source}"

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_name}, params: {n_params:,}")

    if hasattr(model, 'count_params'):
        for k, v in model.count_params().items():
            if isinstance(v, int):
                print(f"  {k}: {v:,}")
    train_ds = TextDataset(train_path, seq_len)
    val_ds = TextDataset(val_path, seq_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=True)
    print(f"Train: {len(train_ds):,} sequences, Val: {len(val_ds):,} sequences")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1
    )

    warmup_steps = min(max_steps // 10, 200)
    min_lr = max_lr / 10

    # Output dir
    out_dir = Path(args.out_dir) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(out_dir / "config.json", "w") as f:
        if args.model == "wyrd_grid":
            json.dump(asdict(grid_config), f, indent=2)
        else:
            json.dump(asdict(config), f, indent=2)

    # Training
    print(f"\nTraining for {max_steps} steps...")
    train_iter = iter(train_loader)
    log_entries = []

    model.train()
    t0 = time.time()
    for step in range(max_steps):
        # Get batch (restart loader if exhausted)
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        # LR schedule
        lr = get_lr(step, warmup_steps, max_steps, max_lr, min_lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Forward + backward
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Logging
        if step % 10 == 0:
            dt = time.time() - t0
            tokens_per_sec = (step + 1) * batch_size * seq_len / dt if dt > 0 else 0
            entry = {
                "step": step, "train_loss": loss.item(), "lr": lr,
                "tokens_per_sec": tokens_per_sec,
            }
            log_entries.append(entry)

        if step % 50 == 0:
            print(f"step {step:5d} | loss {loss.item():.4f} | lr {lr:.2e} | tok/s {tokens_per_sec:,.0f}")

        # Eval
        if step > 0 and step % eval_interval == 0:
            val_loss = evaluate(model, val_loader, device)
            print(f"         | val_loss {val_loss:.4f} | ppl {math.exp(val_loss):.2f}")
            log_entries[-1]["val_loss"] = val_loss

    # Final eval
    val_loss = evaluate(model, val_loader, device)
    total_time = time.time() - t0
    print(f"\nDone. Final val loss: {val_loss:.4f}, ppl: {math.exp(val_loss):.2f}")
    print(f"Total time: {total_time:.1f}s, avg tok/s: {max_steps * batch_size * seq_len / total_time:,.0f}")

    # Save
    torch.save(model.state_dict(), out_dir / "model.pt")
    with open(out_dir / "log.json", "w") as f:
        json.dump(log_entries, f, indent=2)
    print(f"Saved to {out_dir}")

    return val_loss


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train Pick (RWKV-6 → MHA → FFN) or baseline transformer")
    p.add_argument("--model", choices=["pick", "baseline", "onepull", "wyrd", "wyrd_grid"], default="pick")
    p.add_argument("--ffn_type", choices=["swiglu", "rwkv_channel"], default="swiglu")
    p.add_argument("--tiny", action="store_true", help="Quick smoke test config")

    # Model
    p.add_argument("--hidden_dim", type=int, default=320)
    p.add_argument("--n_layers", type=int, default=6)
    p.add_argument("--rwkv_n_heads", type=int, default=10)
    p.add_argument("--rwkv_head_size", type=int, default=32)
    p.add_argument("--mha_n_heads", type=int, default=10)
    p.add_argument("--ffn_mult", type=float, default=2.0)
    p.add_argument("--baseline_layers", type=int, default=None)

    # Wyrd-specific
    p.add_argument("--n_loops", type=int, default=3, help="Wyrd: number of cell iterations")
    p.add_argument("--n_state_tokens", type=int, default=4, help="Wyrd: SKVI virtual tokens")
    p.add_argument("--mha_n_kv_heads", type=int, default=5, help="Wyrd: GQA KV heads")
    p.add_argument("--max_kv_cache_len", type=int, default=128, help="Wyrd: sliding window size")
    p.add_argument("--n_hops", type=int, default=6, help="Wyrd Grid: number of routing hops")

    # Training
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--max_steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval_interval", type=int, default=500)

    # Data
    p.add_argument("--data_source", choices=["math", "text"], default="math",
                   help="Data source: 'math' for synthetic arithmetic, 'text' for wikitext-103")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--max_tokens", type=int, default=None, help="Cap text dataset size")
    p.add_argument("--math_n_train", type=int, default=50000, help="Number of math training problems")
    p.add_argument("--math_n_val", type=int, default=5000, help="Number of math val problems")
    p.add_argument("--difficulty", type=int, default=3, choices=range(1, 6),
                   help="Math difficulty 1-5")
    p.add_argument("--out_dir", default="runs")

    args = p.parse_args()
    train(args)
