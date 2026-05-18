"""
Wyrd Grid: 3x3 grid of TriblockLayer cells with learned adjacency-constrained routing.

Architecture:
  Prelude (1 TriblockLayer) → Grid routing (9 cells, N hops) → Coda (1 TriblockLayer)

Routing: ReLU-gated (ReMoE-style), fully differentiable, naturally sparse.
  Fallback: if all ReLU outputs are zero, defaults to "loop" action to prevent dead hops.
Load balancing: loss-free bias correction (DeepSeek-V3 style), topology-proportional targets.
Stability: input injection at every hop (Huginn pattern), router z-loss.
State: RWKV state travels with the token through the grid.

Actions per cell: move to adjacent neighbor, loop (stay), or extract (exit early).

Known limitation: the "current cell" for determining which router to call is tracked
per-sequence but the router call uses the batch-majority cell. Soft routing weights
are per-sequence, so different sequences weight neighbors differently even though
they see the same neighbor set. This is a prototype simplification.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional

from model import TriblockLayer, TriblockConfig


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class WyrdGridConfig:
    # Model
    hidden_dim: int = 416
    rwkv_n_heads: int = 13
    rwkv_head_size: int = 32
    rwkv_lora_rank: int = 16
    rwkv_decay_lora_rank: int = 32
    mha_n_heads: int = 13
    ffn_mult: float = 2.0
    ffn_type: str = "swiglu"
    vocab_size: int = 50257
    max_seq_len: int = 1024
    dropout: float = 0.0
    # Grid
    grid_rows: int = 3
    grid_cols: int = 3
    n_hops: int = 6
    # Router
    router_dim: int = 64
    router_z_loss_weight: float = 0.01
    # Load balancing
    balance_bias_lr: float = 0.01
    # Training
    variable_hops: bool = True
    hop_mean: float = 6.0
    hop_std: float = 1.5
    min_hops: int = 3
    max_hops: int = 12
    # Input injection
    injection_alpha: float = 0.1

    def to_triblock_config(self):
        return TriblockConfig(
            vocab_size=self.vocab_size,
            hidden_dim=self.hidden_dim,
            n_layers=1,
            rwkv_n_heads=self.rwkv_n_heads,
            rwkv_head_size=self.rwkv_head_size,
            rwkv_lora_rank=self.rwkv_lora_rank,
            rwkv_decay_lora_rank=self.rwkv_decay_lora_rank,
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
# Grid topology
# ---------------------------------------------------------------------------

ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTION_LOOP = 4
ACTION_EXTRACT = 5
N_ACTIONS = 6
ACTION_NAMES = ["up", "down", "left", "right", "loop", "extract"]


def build_adjacency(rows, cols):
    """Build adjacency map: cell_idx → {action_idx: neighbor_cell_idx}."""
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
            actions[ACTION_EXTRACT] = -1

            adj[idx] = actions
            valid_actions[idx] = sorted(actions.keys())

    return adj, valid_actions


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

class CellRouter(nn.Module):
    """Per-cell router with ReLU gating and loop-action fallback.

    When all ReLU outputs are zero (early training), falls back to loop action
    with weight 1.0 to prevent dead hops.
    """

    def __init__(self, hidden_dim, router_dim, n_valid_actions, valid_action_indices):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, router_dim, bias=False),
            nn.ReLU(),
            nn.Linear(router_dim, n_valid_actions, bias=False),
        )
        self.register_buffer(
            'action_indices',
            torch.tensor(valid_action_indices, dtype=torch.long)
        )
        self.n_valid = n_valid_actions

        # Find which local index corresponds to ACTION_LOOP
        self.loop_local_idx = valid_action_indices.index(ACTION_LOOP)

        # Loss-free bias (not a parameter, excluded from gradient)
        self.register_buffer('routing_bias', torch.zeros(n_valid_actions))

    def forward(self, x):
        """
        x: (B, T, D)
        Returns:
            weights: (B, N_ACTIONS) - routing weights (sparse, most zero)
            logits: (B, n_valid) - raw logits for z-loss
        """
        B, T, D = x.shape
        h = x[:, -1, :]  # last-token routing (autoregressive-safe)
        logits = self.net(h)

        biased_logits = logits + self.routing_bias.unsqueeze(0)
        gates = F.relu(biased_logits)

        # Fallback: if all gates are zero, activate loop action
        all_dead = (gates.sum(dim=-1) < 1e-8)  # (B,)
        if all_dead.any():
            fallback = torch.zeros_like(gates)
            fallback[:, self.loop_local_idx] = 1.0
            gates = torch.where(all_dead.unsqueeze(-1), fallback, gates)

        gate_sum = gates.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        weights_local = gates / gate_sum

        weights = torch.zeros(B, N_ACTIONS, device=x.device)
        weights.scatter_(1, self.action_indices.unsqueeze(0).expand(B, -1), weights_local)

        return weights, logits


# ---------------------------------------------------------------------------
# Wyrd Grid Core
# ---------------------------------------------------------------------------

class WyrdGrid(nn.Module):
    """3x3 grid of TriblockLayer cells with learned routing."""

    def __init__(self, config: WyrdGridConfig):
        super().__init__()
        self.config = config
        tc = config.to_triblock_config()

        D = config.hidden_dim
        n_cells = config.n_cells

        self.adj, self.valid_actions = build_adjacency(config.grid_rows, config.grid_cols)

        self.cells = nn.ModuleList([TriblockLayer(tc) for _ in range(n_cells)])
        self.prelude = TriblockLayer(tc)
        self.coda = TriblockLayer(tc)

        self.routers = nn.ModuleList()
        for cell_idx in range(n_cells):
            n_valid = len(self.valid_actions[cell_idx])
            router = CellRouter(D, config.router_dim, n_valid, self.valid_actions[cell_idx])
            self.routers.append(router)

        # Entry router: learns where tokens enter the grid
        self.entry_router = nn.Sequential(
            nn.Linear(D, config.router_dim, bias=False),
            nn.ReLU(),
            nn.Linear(config.router_dim, n_cells, bias=False),
        )

        self.inject_gate = nn.Linear(D, D, bias=False)

        # Topology-proportional target utilization
        neighbor_counts = []
        for cell_idx in range(n_cells):
            n_neighbors = sum(1 for a in self.valid_actions[cell_idx]
                            if a not in (ACTION_LOOP, ACTION_EXTRACT))
            neighbor_counts.append(n_neighbors)
        total_neighbors = sum(neighbor_counts)
        targets = torch.tensor([n / total_neighbors for n in neighbor_counts])
        self.register_buffer('cell_target_util', targets)

        self.hop_emb = nn.Embedding(config.max_hops, D)

    def forward(self, x, n_hops=None):
        """
        x: (B, T, D)
        Returns: (x, aux_dict)
        """
        B, T, D = x.shape
        device = x.device

        # Determine hop count
        if n_hops is None:
            if self.training and self.config.variable_hops:
                n_hops = int(round(max(self.config.min_hops, min(self.config.max_hops,
                    torch.normal(mean=self.config.hop_mean, std=self.config.hop_std,
                                 size=(1,)).item()))))
            else:
                n_hops = self.config.n_hops

        # --- Prelude ---
        x, prelude_state = self.prelude(x)
        e = x.detach().clone()  # detach: no gradient through injection path

        # --- Grid routing with soft position distribution ---
        # Instead of tracking "the token IS at cell X," we track
        # "the token has probability P_i of being at each cell i."
        # This ensures all reachable cells get gradient.
        H = self.config.rwkv_n_heads
        S = self.config.rwkv_head_size
        n_cells = self.config.n_cells
        # Learned entry: router decides where each sequence enters the grid
        entry_logits = self.entry_router(x[:, -1, :])  # (B, n_cells)
        position = F.softmax(entry_logits, dim=-1)  # (B, n_cells)

        cell_states = [torch.zeros(B, H, S, S, dtype=torch.float32, device=device)
                       for _ in range(n_cells)]

        # Seed cells with prelude state weighted by entry probability
        if prelude_state is not None:
            for c in range(n_cells):
                w = position[:, c].view(B, 1, 1, 1)
                cell_states[c] = (w * prelude_state).detach()

        cell_visits = torch.zeros(n_cells, device=device)
        all_z_logits = []

        # Precompute adjacency as a transition structure:
        # For each source cell, which target cells can it reach (excluding extract)?
        # adj_targets[src] = [(action_idx, target_cell_idx), ...]
        adj_targets = {}
        for src in range(n_cells):
            targets = []
            for action_idx, target_cell in self.adj[src].items():
                if action_idx != ACTION_EXTRACT and target_cell != -1:
                    targets.append((action_idx, target_cell))
            adj_targets[src] = targets

        for hop in range(n_hops):
            hop_embed = self.hop_emb(torch.tensor(hop, device=device))
            x_hopped = x + hop_embed.unsqueeze(0).unsqueeze(0)

            # For each cell with nonzero position probability:
            # 1. Run its router to get action weights
            # 2. Run its reachable neighbor cells
            # 3. Accumulate weighted outputs and new position distribution

            x_new = torch.zeros_like(x)
            new_position = torch.zeros_like(position)
            total_contrib = torch.zeros(B, 1, 1, device=device)

            # Only process cells where at least one sequence has nonzero probability
            active_cells = (position.max(dim=0).values > 1e-4).nonzero(as_tuple=True)[0]

            for src_idx in active_cells.tolist():
                src_prob = position[:, src_idx]  # (B,)
                if src_prob.max().item() < 1e-4:
                    continue

                # Run this cell's router
                router = self.routers[src_idx]
                weights, logits = router(x_hopped)  # (B, N_ACTIONS), (B, n_valid)
                all_z_logits.append(logits)

                # Run each reachable neighbor
                for action_idx, tgt_idx in adj_targets[src_idx]:
                    action_w = weights[:, action_idx]  # (B,)
                    # Effective weight = prob of being at src * action weight
                    eff_w = src_prob * action_w  # (B,)

                    if eff_w.max().item() < 1e-6:
                        continue

                    cell_out, new_state = self.cells[tgt_idx](x_hopped, cell_states[tgt_idx])

                    # Accumulate output
                    eff_w_exp = eff_w.view(B, 1, 1)
                    x_new += eff_w_exp * cell_out
                    total_contrib += eff_w_exp

                    # Accumulate new position
                    new_position[:, tgt_idx] += eff_w

                    # Update cell state (weighted blend, detached)
                    w_state = eff_w.view(B, 1, 1, 1)
                    cell_states[tgt_idx] = (
                        w_state * new_state + (1 - w_state) * cell_states[tgt_idx]
                    ).detach()

                    cell_visits[tgt_idx] += eff_w.sum().item()

            # Normalize output
            total_contrib = total_contrib.clamp(min=1e-8)
            x = x_new / total_contrib

            # Normalize position distribution
            pos_sum = new_position.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            position = new_position / pos_sum

            # Input injection (Huginn pattern)
            injection = torch.sigmoid(self.inject_gate(e)) * e
            x = x + self.config.injection_alpha * injection

        # --- Coda ---
        x, _ = self.coda(x)

        # --- Auxiliary losses ---
        # Z-loss: penalizes large logit magnitudes AND all-negative collapse
        z_loss = torch.tensor(0.0, device=device)
        if all_z_logits:
            for logits in all_z_logits:
                lse = torch.logsumexp(logits, dim=-1)
                z_loss = z_loss + lse.square().mean()
                # Also penalize very negative logsumexp (routing collapse)
                z_loss = z_loss + F.relu(-lse - 2.0).mean()
            z_loss = z_loss / len(all_z_logits)

        # Loss-free bias update (cell-level, no gradient)
        if self.training:
            with torch.no_grad():
                total_visits = cell_visits.sum().clamp(min=1.0)
                visit_fractions = cell_visits / total_visits
                for cell_idx in range(self.config.n_cells):
                    target = self.cell_target_util[cell_idx]
                    actual = visit_fractions[cell_idx]
                    error = actual - target
                    self.routers[cell_idx].routing_bias -= (
                        self.config.balance_bias_lr * error.sign()
                    )

        aux = {
            'z_loss': z_loss * self.config.router_z_loss_weight,
            'cell_visits': cell_visits,
            'n_hops': n_hops,
            'position': position,  # (B, n_cells) final position distribution
        }

        return x, aux


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class WyrdGridModel(nn.Module):
    """Wyrd Grid language model."""

    def __init__(self, config: WyrdGridConfig):
        super().__init__()
        self.config = config
        D = config.hidden_dim

        self.tok_emb = nn.Embedding(config.vocab_size, D)
        self.pos_emb = nn.Embedding(config.max_seq_len, D)
        self.drop = nn.Dropout(config.dropout)

        self.grid = WyrdGrid(config)

        self.ln_f = nn.LayerNorm(D)
        self.lm_head = nn.Linear(D, config.vocab_size, bias=False)

        # Weight tying
        self.tok_emb.weight = self.lm_head.weight

        self.apply(self._init_weights)
        self._init_rwkv_params()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_rwkv_params(self):
        all_layers = list(self.grid.cells) + [self.grid.prelude, self.grid.coda]
        for layer in all_layers:
            rwkv = layer.rwkv
            with torch.no_grad():
                nn.init.uniform_(rwkv.time_decay, -5.0, -3.0)
                nn.init.uniform_(rwkv.time_faaaa, -0.5, 0.5)
                nn.init.normal_(rwkv.time_maa_w1, std=0.01)
                nn.init.normal_(rwkv.time_maa_w2, std=0.01)
                nn.init.normal_(rwkv.td_w1, std=0.01)
                nn.init.normal_(rwkv.td_w2, std=0.01)
                for p in [rwkv.time_maa_x, rwkv.time_maa_w, rwkv.time_maa_k,
                          rwkv.time_maa_v, rwkv.time_maa_r, rwkv.time_maa_g]:
                    nn.init.uniform_(p, 0.0, 1.0)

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
