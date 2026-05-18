"""
Wyrd Grid v2: MHA-only cells with hard routing.

Changes from v1 (wyrd_grid.py):
  - Cells are MHABlock (pre-norm MHA + SwiGLU), no RWKV
  - Hard routing: argmax, 1 cell per hop per sequence
  - No RWKV state, no soft position distribution
  - D=480 (vs 416) to match ~51M param budget after dropping RWKV

Same as v1:
  - 3x3 grid, adjacency constraints, prelude + coda
  - Per-cell ReLU-gated routers, loss-free bias correction
  - Entry router, hop embeddings, input injection, z-loss
  - Variable hop count during training
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

from model import MultiHeadAttention, make_ffn, TriblockConfig


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class WyrdGridV2Config:
    hidden_dim: int = 480
    mha_n_heads: int = 15          # 15 x 32 = 480
    ffn_mult: float = 2.0
    ffn_type: str = "swiglu"       # must be "swiglu" (no RWKV channel mixing)
    vocab_size: int = 50257
    max_seq_len: int = 1024
    dropout: float = 0.0

    grid_rows: int = 3
    grid_cols: int = 3
    n_hops: int = 6

    router_dim: int = 64
    router_z_loss_weight: float = 0.01
    balance_bias_lr: float = 0.01

    variable_hops: bool = True
    hop_mean: float = 6.0
    hop_std: float = 1.5
    min_hops: int = 3
    max_hops: int = 12

    injection_alpha: float = 0.1

    def to_triblock_config(self):
        """TriblockConfig for MHA + FFN. RWKV fields set but unused."""
        return TriblockConfig(
            vocab_size=self.vocab_size,
            hidden_dim=self.hidden_dim,
            n_layers=1,
            rwkv_n_heads=self.mha_n_heads,
            rwkv_head_size=self.hidden_dim // self.mha_n_heads,
            rwkv_lora_rank=16,
            rwkv_decay_lora_rank=32,
            mha_n_heads=self.mha_n_heads,
            mha_n_kv_heads=0,
            stateful_q=False,
            ffn_mult=self.ffn_mult,
            ffn_type=self.ffn_type,
            max_seq_len=self.max_seq_len,
            dropout=self.dropout,
        )

    @property
    def n_cells(self):
        return self.grid_rows * self.grid_cols


# ---------------------------------------------------------------------------
# MHA Block (standard transformer block, no RWKV)
# ---------------------------------------------------------------------------

class MHABlock(nn.Module):
    """Pre-norm transformer block: LN -> MHA -> residual, LN -> FFN -> residual."""

    def __init__(self, config: TriblockConfig):
        super().__init__()
        D = config.hidden_dim
        self.ln_mha = nn.LayerNorm(D)
        self.mha = MultiHeadAttention(config)
        self.ln_ffn = nn.LayerNorm(D)
        self.ffn = make_ffn(config)

    def forward(self, x):
        """x: (B, T, D) -> (B, T, D)"""
        x = x + self.mha(self.ln_mha(x))
        x = x + self.ffn(self.ln_ffn(x))
        return x


# ---------------------------------------------------------------------------
# Grid topology (no extract action)
# ---------------------------------------------------------------------------

ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTION_LOOP = 4
N_ACTIONS = 5
ACTION_NAMES = ["up", "down", "left", "right", "loop"]


def build_adjacency(rows, cols):
    """Build adjacency: cell_idx -> {action_idx: neighbor_cell_idx}."""
    adj = {}
    valid_actions = {}
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            actions = {}
            if r > 0:
                actions[ACTION_UP] = (r - 1) * cols + c
            if r < rows - 1:
                actions[ACTION_DOWN] = (r + 1) * cols + c
            if c > 0:
                actions[ACTION_LEFT] = r * cols + (c - 1)
            if c < cols - 1:
                actions[ACTION_RIGHT] = r * cols + (c + 1)
            actions[ACTION_LOOP] = idx
            adj[idx] = actions
            valid_actions[idx] = sorted(actions.keys())
    return adj, valid_actions


# ---------------------------------------------------------------------------
# Per-cell router (hard selection)
# ---------------------------------------------------------------------------

class CellRouter(nn.Module):
    """Per-cell router. ReLU gating, argmax hard selection, loop fallback."""

    def __init__(self, hidden_dim, router_dim, valid_action_indices, adj):
        super().__init__()
        n_valid = len(valid_action_indices)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, router_dim, bias=False),
            nn.ReLU(),
            nn.Linear(router_dim, n_valid, bias=False),
        )
        self.loop_local_idx = valid_action_indices.index(ACTION_LOOP)

        # Loss-free routing bias (not a parameter)
        self.register_buffer('routing_bias', torch.zeros(n_valid))

        # Precomputed: local action index -> target cell index
        targets = [adj[a] for a in valid_action_indices]
        self.register_buffer('target_map', torch.tensor(targets, dtype=torch.long))

    def forward(self, x):
        """
        x: (N, T, D)
        Returns:
            targets: (N,) target cell for each sequence
            logits: (N, n_valid) raw logits for z-loss
        """
        h = x[:, -1, :]  # last-token routing (autoregressive-safe)
        logits = self.net(h)
        biased = logits + self.routing_bias.unsqueeze(0)
        gates = F.relu(biased)

        selected = gates.argmax(dim=-1)
        # Fallback: if all gates are zero, loop
        all_dead = (gates.sum(dim=-1) < 1e-8)
        if all_dead.any():
            selected = selected.clone()
            selected[all_dead] = self.loop_local_idx

        return self.target_map[selected], logits


# ---------------------------------------------------------------------------
# Wyrd Grid v2 Core
# ---------------------------------------------------------------------------

class WyrdGridV2(nn.Module):
    """3x3 grid of MHABlock cells with hard routing."""

    def __init__(self, config: WyrdGridV2Config):
        super().__init__()
        self.config = config
        tc = config.to_triblock_config()
        D = config.hidden_dim
        n_cells = config.n_cells

        self.adj, self.valid_actions = build_adjacency(config.grid_rows, config.grid_cols)

        self.cells = nn.ModuleList([MHABlock(tc) for _ in range(n_cells)])
        self.prelude = MHABlock(tc)
        self.coda = MHABlock(tc)

        self.routers = nn.ModuleList()
        for cell_idx in range(n_cells):
            self.routers.append(CellRouter(
                D, config.router_dim,
                self.valid_actions[cell_idx],
                self.adj[cell_idx],
            ))

        self.entry_router = nn.Sequential(
            nn.Linear(D, config.router_dim, bias=False),
            nn.ReLU(),
            nn.Linear(config.router_dim, n_cells, bias=False),
        )

        self.inject_gate = nn.Linear(D, D, bias=False)

        # Topology-proportional utilization targets
        neighbor_counts = []
        for cell_idx in range(n_cells):
            n = sum(1 for a in self.valid_actions[cell_idx] if a != ACTION_LOOP)
            neighbor_counts.append(n)
        total = sum(neighbor_counts)
        self.register_buffer('cell_target_util',
                             torch.tensor([c / total for c in neighbor_counts]))

        self.hop_emb = nn.Embedding(config.max_hops, D)

    def forward(self, x, n_hops=None):
        """
        x: (B, T, D)
        Returns: (x, aux_dict)
        """
        B, T, D = x.shape
        device = x.device

        # Hop count
        if n_hops is None:
            if self.training and self.config.variable_hops:
                n_hops = int(round(max(self.config.min_hops, min(self.config.max_hops,
                    torch.normal(mean=self.config.hop_mean, std=self.config.hop_std,
                                 size=(1,)).item()))))
            else:
                n_hops = self.config.n_hops

        # --- Prelude ---
        x = self.prelude(x)
        e = x.detach().clone()

        # --- Entry routing (hard) ---
        entry_logits = self.entry_router(x[:, -1, :])
        current_cells = entry_logits.argmax(dim=-1)  # (B,)

        cell_visits = torch.zeros(self.config.n_cells, device=device)
        all_z_logits = []

        for hop in range(n_hops):
            hop_emb = self.hop_emb(torch.tensor(hop, device=device))
            x_hopped = x + hop_emb.unsqueeze(0).unsqueeze(0)

            # --- Phase 1: Routing ---
            next_cells = torch.empty(B, dtype=torch.long, device=device)

            for src_idx in current_cells.unique().tolist():
                mask = (current_cells == src_idx)
                targets, logits = self.routers[src_idx](x_hopped[mask])
                next_cells[mask] = targets
                all_z_logits.append(logits)

            # --- Phase 2: Cell computation ---
            # Gather-scatter pattern: avoids in-place ops on zero tensors,
            # keeps autograd graph intact so LM loss flows to cell params.
            cell_outputs = []
            cell_indices = []

            for tgt_idx in next_cells.unique().tolist():
                mask = (next_cells == tgt_idx)
                indices = mask.nonzero(as_tuple=True)[0]
                cell_out = self.cells[tgt_idx](x_hopped[indices])
                cell_outputs.append(cell_out)
                cell_indices.append(indices)
                cell_visits[tgt_idx] += indices.shape[0]

            # Reassemble in original batch order
            all_out = torch.cat(cell_outputs, dim=0)
            all_idx = torch.cat(cell_indices)
            x = all_out[all_idx.argsort()]

            # Input injection (Huginn pattern)
            injection = torch.sigmoid(self.inject_gate(e)) * e
            x = x + self.config.injection_alpha * injection

            current_cells = next_cells

        # --- Coda ---
        x = self.coda(x)

        # --- Z-loss ---
        z_loss = torch.tensor(0.0, device=device)
        if all_z_logits:
            for logits in all_z_logits:
                lse = torch.logsumexp(logits, dim=-1)
                z_loss = z_loss + lse.square().mean()
                z_loss = z_loss + F.relu(-lse - 2.0).mean()
            z_loss = z_loss / len(all_z_logits)

        # --- Loss-free bias correction ---
        if self.training:
            with torch.no_grad():
                total_v = cell_visits.sum().clamp(min=1.0)
                fracs = cell_visits / total_v
                for ci in range(self.config.n_cells):
                    error = fracs[ci] - self.cell_target_util[ci]
                    self.routers[ci].routing_bias -= (
                        self.config.balance_bias_lr * error.sign()
                    )

        return x, {
            'z_loss': z_loss * self.config.router_z_loss_weight,
            'cell_visits': cell_visits,
            'n_hops': n_hops,
            'final_cells': current_cells,
        }


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class WyrdGridV2Model(nn.Module):
    """Wyrd Grid v2 language model: MHA-only cells, hard routing."""

    def __init__(self, config: WyrdGridV2Config):
        super().__init__()
        self.config = config
        D = config.hidden_dim

        self.tok_emb = nn.Embedding(config.vocab_size, D)
        self.pos_emb = nn.Embedding(config.max_seq_len, D)
        self.drop = nn.Dropout(config.dropout)

        self.grid = WyrdGridV2(config)

        self.ln_f = nn.LayerNorm(D)
        self.lm_head = nn.Linear(D, config.vocab_size, bias=False)

        # Weight tying
        self.tok_emb.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        device = idx.device

        pos = torch.arange(0, T, dtype=torch.long, device=device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        x, aux = self.grid(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            loss = loss + aux['z_loss']

        return logits, loss

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        embed = self.tok_emb.weight.numel()
        prelude = sum(p.numel() for p in self.grid.prelude.parameters())
        coda = sum(p.numel() for p in self.grid.coda.parameters())
        cells = sum(sum(p.numel() for p in c.parameters()) for c in self.grid.cells)
        routers = sum(sum(p.numel() for p in r.parameters()) for r in self.grid.routers)
        return {
            "total": total,
            "embedding (tied)": embed,
            "prelude": prelude,
            "grid_cells (9)": cells,
            "coda": coda,
            "routers": routers,
            "lm_head": "(tied with embedding)",
        }
