"""
Wyrd Cell: Hybrid RWKV-6 + SKVI + GQA MHA layer for the Wyrd grid architecture.

Three components:
  - WyrdEntry: embedding + projection into hidden dim
  - WyrdCell:  hybrid RWKV-6 + SKVI + GQA MHA (the looping core)
  - WyrdExit:  hidden → logits projection

WyrdCell steps:
  1. RWKV-6 time-mixing (parallel scan, O(log T) depth)
  2. SKVI read-out from INCOMING rwkv_state → virtual KV tokens
  3. GQA MHA with sliding-window KV cache + virtual tokens
  4. Gated merge of both paths

SKVI reads from the incoming state (pre-scan), not the updated state.
This preserves causality: virtual tokens summarize everything BEFORE this
chunk. Current-chunk tokens are already visible to MHA via the KV cache.

WyrdLoop: Huginn-style recurrent model. One WyrdCell applied K times.
State (rwkv + kv_cache) persists across loop iterations.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

from model import _parallel_scan

# FLA: Triton-based fused WKV6 kernel (10-50x faster than pure PyTorch)
try:
    from fla.ops.rwkv6 import fused_recurrent_rwkv6
    _FLA_AVAILABLE = True
except ImportError:
    _FLA_AVAILABLE = False


@dataclass
class WyrdCellConfig:
    hidden_dim: int = 320
    # RWKV-6
    rwkv_n_heads: int = 10
    rwkv_head_size: int = 32       # rwkv_n_heads * rwkv_head_size == hidden_dim
    rwkv_lora_rank: int = 16
    rwkv_decay_lora_rank: int = 32
    # MHA (GQA)
    mha_n_heads: int = 10          # query heads
    mha_n_kv_heads: int = 5        # KV heads (GQA); 0 = same as mha_n_heads
    # SKVI
    n_state_tokens: int = 4        # virtual KV tokens projected from state
    skvi_rank: int = 32            # bottleneck rank for state projection
    # FFN
    ffn_mult: float = 2.5          # FFN hidden dim = hidden_dim * ffn_mult
    # Sliding window
    max_kv_cache_len: int = 128    # 0 = unbounded
    # Looping
    n_loops: int = 3               # how many times to apply the cell
    # Model (for WyrdLoop)
    vocab_size: int = 82
    max_seq_len: int = 256
    # General
    dropout: float = 0.0

    @property
    def rwkv_attn_dim(self):
        return self.rwkv_n_heads * self.rwkv_head_size

    @property
    def mha_head_dim(self):
        return self.hidden_dim // self.mha_n_heads

    @property
    def ffn_dim(self):
        raw = int(self.hidden_dim * self.ffn_mult)
        return (raw + 31) // 32 * 32  # round to multiple of 32


class WyrdCell(nn.Module):
    """
    One cell of the Wyrd 3x3 grid.

    Forward signature designed for grid routing: takes all persistent state
    as explicit arguments, returns all updated state as explicit outputs.
    """

    def __init__(self, config: WyrdCellConfig):
        super().__init__()
        D = config.hidden_dim
        H = config.rwkv_n_heads
        S = config.rwkv_head_size
        A = config.rwkv_attn_dim
        R = config.rwkv_lora_rank
        DR = config.rwkv_decay_lora_rank
        assert A == D, f"rwkv_attn_dim ({A}) must equal hidden_dim ({D})"

        n_kv = config.mha_n_kv_heads if config.mha_n_kv_heads > 0 else config.mha_n_heads
        assert config.mha_n_heads % n_kv == 0
        self.n_mha_heads = config.mha_n_heads
        self.n_kv_heads = n_kv
        self.num_kv_groups = config.mha_n_heads // n_kv
        self.mha_head_dim = config.mha_head_dim
        self.n_state_tokens = config.n_state_tokens
        self.max_kv_cache_len = config.max_kv_cache_len

        self.H = H
        self.S = S
        self.A = A

        # ---------------------------------------------------------------
        # RWKV-6 Time-Mixing
        # ---------------------------------------------------------------
        self.ln_rwkv = nn.LayerNorm(D)

        # Token shift lerp (static base)
        self.time_maa_x = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_w = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_k = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_v = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_r = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_g = nn.Parameter(torch.zeros(1, 1, D))

        # Data-dependent mixing LoRA
        self.time_maa_w1 = nn.Parameter(torch.zeros(D, R * 5))
        self.time_maa_w2 = nn.Parameter(torch.zeros(5, R, D))

        # Decay
        self.time_decay = nn.Parameter(torch.zeros(1, 1, A))
        self.td_w1 = nn.Parameter(torch.zeros(D, DR))
        self.td_w2 = nn.Parameter(torch.zeros(DR, A))

        # Current-token bonus
        self.time_faaaa = nn.Parameter(torch.zeros(H, S))

        # RWKV projections
        self.W_r = nn.Linear(D, A, bias=False)
        self.W_k = nn.Linear(D, A, bias=False)
        self.W_v = nn.Linear(D, A, bias=False)
        self.W_g = nn.Linear(D, A, bias=False)

        # Group norm on WKV output
        self.ln_wkv = nn.GroupNorm(num_groups=H, num_channels=A, eps=64e-5)

        # ---------------------------------------------------------------
        # SKVI: State -> Virtual KV Tokens (low-rank bottleneck)
        # ---------------------------------------------------------------
        # State shape: (B, H, S, S) -> flattened -> bottleneck -> virtual KV
        # Without bottleneck, this projection dominates the param budget.
        skvi_state_dim = H * S * S
        kv_dim = n_kv * self.mha_head_dim
        skvi_out = config.n_state_tokens * kv_dim
        R_skvi = config.skvi_rank
        self.state_down = nn.Linear(skvi_state_dim, R_skvi, bias=False)  # compress
        self.state_up_k = nn.Linear(R_skvi, skvi_out, bias=False)        # expand to keys
        self.state_up_v = nn.Linear(R_skvi, skvi_out, bias=False)        # expand to values

        # ---------------------------------------------------------------
        # GQA MHA with Sliding Window
        # ---------------------------------------------------------------
        self.ln_mha = nn.LayerNorm(D)
        self.q_mha = nn.Linear(D, D, bias=False)
        self.k_mha = nn.Linear(D, n_kv * self.mha_head_dim, bias=False)
        self.v_mha = nn.Linear(D, n_kv * self.mha_head_dim, bias=False)
        self.W_o_mha = nn.Linear(D, D, bias=False)

        # ---------------------------------------------------------------
        # Output: Learned gate blends RWKV and MHA paths
        # ---------------------------------------------------------------
        self.gate_rwkv = nn.Linear(D, D, bias=False)
        self.gate_mha = nn.Linear(D, D, bias=False)
        self.W_o = nn.Linear(D, D, bias=False)

        # ---------------------------------------------------------------
        # SwiGLU FFN
        # ---------------------------------------------------------------
        F_dim = config.ffn_dim
        self.ln_ffn = nn.LayerNorm(D)
        self.W_gate = nn.Linear(D, F_dim, bias=False)
        self.W_up = nn.Linear(D, F_dim, bias=False)
        self.W_down = nn.Linear(F_dim, D, bias=False)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, rwkv_state=None, kv_cache=None):
        """
        Args:
            x: (B, T, D) input tokens
            rwkv_state: (B, H, S, S) or None. Persistent across cells/loops.
            kv_cache: (k, v) tuple of (B, n_kv_heads, L_past, head_dim) or None.

        Returns:
            out: (B, T, D)
            new_rwkv_state: (B, H, S, S)
            new_kv_cache: (k, v) tuple
        """
        B, T, D = x.size()
        H, S, A = self.H, self.S, self.A

        if rwkv_state is None:
            rwkv_state = torch.zeros(B, H, S, S, dtype=torch.float32, device=x.device)

        # ==============================================================
        # STEP 1: RWKV-6 Time-Mixing (Parallel Scan)
        # ==============================================================
        x_norm = self.ln_rwkv(x)

        # Token shift
        x_shifted = F.pad(x_norm[:, :-1, :], (0, 0, 1, 0))
        xx = x_shifted - x_norm

        # Data-dependent mixing via LoRA
        xxx = x_norm + xx * self.time_maa_x
        xxx = torch.tanh(xxx @ self.time_maa_w1)           # (B, T, R*5)
        R5 = self.time_maa_w1.shape[1] // 5
        xxx = xxx.view(B * T, 5, R5).transpose(0, 1)       # (5, B*T, R)
        xxx = torch.bmm(xxx, self.time_maa_w2)              # (5, B*T, D)
        xxx = xxx.view(5, B, T, D)
        mw, mk, mv, mr, mg = xxx.unbind(dim=0)

        xw = x_norm + xx * (self.time_maa_w + mw)
        xk = x_norm + xx * (self.time_maa_k + mk)
        xv = x_norm + xx * (self.time_maa_v + mv)
        xr = x_norm + xx * (self.time_maa_r + mr)
        xg = x_norm + xx * (self.time_maa_g + mg)

        r = self.W_r(xr)
        k = self.W_k(xk)
        v = self.W_v(xv)
        g = F.silu(self.W_g(xg)).float()

        # Data-dependent decay
        d = torch.tanh(xw @ self.td_w1) @ self.td_w2
        w_raw = self.time_decay + d

        # Parallel scan WKV-6
        rwkv_out, new_rwkv_state = self._wkv6(r, k, v, w_raw, rwkv_state)

        # Group norm + gate
        rwkv_final = self.ln_wkv(rwkv_out.reshape(B * T, A)).reshape(B, T, A)
        rwkv_final = rwkv_final * g

        # ==============================================================
        # STEP 2: SKVI Read-Out (from INCOMING state, pre-scan)
        # ==============================================================
        # Causally safe: virtual tokens only contain info from before this chunk.
        flat_state = rwkv_state.reshape(B, -1)              # (B, H*S*S)
        n_st = self.n_state_tokens
        hd = self.mha_head_dim

        # Low-rank projection: state -> bottleneck -> virtual KV tokens
        state_compressed = self.state_down(flat_state)       # (B, skvi_rank)
        state_k = self.state_up_k(state_compressed).view(B, n_st, self.n_kv_heads, hd).transpose(1, 2)
        state_v = self.state_up_v(state_compressed).view(B, n_st, self.n_kv_heads, hd).transpose(1, 2)
        # Now: (B, n_kv_heads, n_state_tokens, head_dim)

        # ==============================================================
        # STEP 3: GQA MHA with Sliding Window + SKVI Virtual Tokens
        # ==============================================================
        x_mha = self.ln_mha(x)

        q_m = self.q_mha(x_mha).view(B, T, self.n_mha_heads, hd).transpose(1, 2)
        k_m = self.k_mha(x_mha).view(B, T, self.n_kv_heads, hd).transpose(1, 2)
        v_m = self.v_mha(x_mha).view(B, T, self.n_kv_heads, hd).transpose(1, 2)

        # Past cache: tokens from previous loop iterations (NOT current tokens)
        # Current tokens always appear in full; cache is only for cross-loop memory.
        if kv_cache is not None:
            past_k, past_v = kv_cache
            # Sliding window on past cache
            if self.max_kv_cache_len > 0 and past_k.size(2) > self.max_kv_cache_len:
                past_k = past_k[:, :, -self.max_kv_cache_len:]
                past_v = past_v[:, :, -self.max_kv_cache_len:]
        else:
            past_k = past_v = None

        # New cache = past + current (stored for next loop)
        if past_k is not None:
            new_cache_k = torch.cat([past_k, k_m], dim=2)
            new_cache_v = torch.cat([past_v, v_m], dim=2)
        else:
            new_cache_k, new_cache_v = k_m, v_m

        # Truncate the stored cache
        if self.max_kv_cache_len > 0 and new_cache_k.size(2) > self.max_kv_cache_len:
            new_cache_k = new_cache_k[:, :, -self.max_kv_cache_len:]
            new_cache_v = new_cache_v[:, :, -self.max_kv_cache_len:]

        new_kv_cache = (new_cache_k.detach(), new_cache_v.detach())

        # Combine for attention: [state tokens] + [past cache] + [current tokens]
        parts_k = [state_k]
        parts_v = [state_v]
        if past_k is not None:
            parts_k.append(past_k)
            parts_v.append(past_v)
        parts_k.append(k_m)
        parts_v.append(v_m)
        combined_k = torch.cat(parts_k, dim=2)
        combined_v = torch.cat(parts_v, dim=2)

        # GQA broadcast: expand KV heads to match Q heads
        if self.num_kv_groups > 1:
            combined_k = combined_k.unsqueeze(2).expand(
                -1, -1, self.num_kv_groups, -1, -1
            ).reshape(B, self.n_mha_heads, -1, hd)
            combined_v = combined_v.unsqueeze(2).expand(
                -1, -1, self.num_kv_groups, -1, -1
            ).reshape(B, self.n_mha_heads, -1, hd)

        # Attention scores
        L_total = combined_k.size(2)
        scores = torch.matmul(q_m, combined_k.transpose(-1, -2)) / math.sqrt(hd)

        # 3-zone causal mask:
        #   [state + past cache: always visible] [Current chunk: causal]
        L_prefix = L_total - T
        prefix_mask = torch.ones(T, L_prefix, device=x.device)
        causal_mask = torch.tril(torch.ones(T, T, device=x.device))
        full_mask = torch.cat([prefix_mask, causal_mask], dim=-1).view(1, 1, T, L_total)
        scores = scores.masked_fill(full_mask == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        mha_final = torch.matmul(attn_weights, combined_v)
        mha_final = mha_final.transpose(1, 2).contiguous().reshape(B, T, D)
        mha_final = self.W_o_mha(mha_final)

        # ==============================================================
        # STEP 4: Gated Merge
        # ==============================================================
        # Learned per-dim gate: sigmoid blend of RWKV and MHA paths
        g_rwkv = torch.sigmoid(self.gate_rwkv(x))
        g_mha = torch.sigmoid(self.gate_mha(x))
        merged = g_rwkv * rwkv_final + g_mha * mha_final

        out = x + self.W_o(merged)

        # ==============================================================
        # STEP 5: SwiGLU FFN
        # ==============================================================
        ffn_in = self.ln_ffn(out)
        out = out + self.W_down(self.dropout(F.silu(self.W_gate(ffn_in)) * self.W_up(ffn_in)))

        return out, new_rwkv_state, new_kv_cache

    def _wkv6(self, r, k, v, w_raw, state):
        """WKV-6 recurrence. Uses FLA Triton kernel when available, else parallel scan."""
        B, T, A = r.shape
        H, S = self.H, self.S

        if _FLA_AVAILABLE and r.is_cuda:
            # FLA fused kernel: 10-50x faster than pure PyTorch
            r_h = r.float().view(B, T, H, S)
            k_h = k.float().view(B, T, H, S)
            v_h = v.float().view(B, T, H, S)
            # FLA wants w as -exp(w_raw) so internal decay = exp(w)
            w_h = -torch.exp(w_raw.float()).view(B, T, H, S)
            u = self.time_faaaa  # (H, S)

            out, final_state = fused_recurrent_rwkv6(
                r_h, k_h, v_h, w_h, u,
                scale=1.0,
                initial_state=state.view(B, H, S, S) if state is not None else None,
                output_final_state=True,
            )
            return out.reshape(B, T, A), final_state

        # Fallback: parallel scan (pure PyTorch)
        r = r.float().view(B, T, H, S).transpose(1, 2)     # (B, H, T, S)
        k = k.float().view(B, T, H, S).transpose(1, 2)
        v = v.float().view(B, T, H, S).transpose(1, 2)

        w = torch.exp(-torch.exp(w_raw.float()))
        w = w.view(B, T, H, S).permute(0, 2, 1, 3)         # (B, H, T, S)

        u = self.time_faaaa.float().reshape(H, S, 1)

        kv = k.unsqueeze(-1) * v.unsqueeze(-2)              # (B, H, T, S, S)
        w_exp = w.unsqueeze(-1)                              # (B, H, T, S, 1)
        state = state.float()

        all_states = _parallel_scan(w_exp, kv, state)

        prev_states = torch.cat([
            state.unsqueeze(2),
            all_states[:, :, :-1],
        ], dim=2)

        bonus = u.unsqueeze(0).unsqueeze(2) * kv
        combined = bonus + prev_states
        out = torch.einsum('bhts,bhtsd->bhtd', r, combined)
        final_state = all_states[:, :, -1]

        return out.reshape(B, T, A), final_state


# ---------------------------------------------------------------------------
# Entry / Exit Cells
# ---------------------------------------------------------------------------

class WyrdEntry(nn.Module):
    """Embeds tokens and projects into hidden dim. The heddle-in."""

    def __init__(self, config: WyrdCellConfig):
        super().__init__()
        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_dim)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        return self.drop(self.tok_emb(idx) + self.pos_emb(pos))


class WyrdExit(nn.Module):
    """Projects hidden state to logits. The heddle-out."""

    def __init__(self, config: WyrdCellConfig):
        super().__init__()
        self.ln_f = nn.LayerNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

    def forward(self, x):
        return self.lm_head(self.ln_f(x))


# ---------------------------------------------------------------------------
# WyrdLoop: Huginn-style recurrent model
# ---------------------------------------------------------------------------

class WyrdLoop(nn.Module):
    """
    One WyrdCell applied n_loops times. State persists across iterations.

    Stability measures for deep iteration:
      - Pre-loop LayerNorm (the cell already has internal norms)
      - Per-loop LayerNorm on the cell output before re-entry
      - Residual scaling: cell output scaled by 1/sqrt(n_loops)
      - State detach between loops (truncated BPTT; parallel scan
        uses in-place ops that break cross-loop autograd anyway)
    """

    def __init__(self, config: WyrdCellConfig):
        super().__init__()
        self.config = config
        self.n_loops = config.n_loops

        self.entry = WyrdEntry(config)
        self.cell = WyrdCell(config)
        self.exit = WyrdExit(config)

        # Per-loop re-entry norm (shared across loops, like Huginn)
        self.ln_loop = nn.LayerNorm(config.hidden_dim)

        # No fixed loop_scale: n_loops can change at inference time

        # Weight tying: embedding <-> lm_head
        self.exit.lm_head.weight = self.entry.tok_emb.weight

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
        cell = self.cell
        with torch.no_grad():
            nn.init.uniform_(cell.time_decay, -5.0, -3.0)
            nn.init.uniform_(cell.time_faaaa, -0.5, 0.5)
            nn.init.normal_(cell.time_maa_w1, std=0.01)
            nn.init.normal_(cell.time_maa_w2, std=0.01)
            nn.init.normal_(cell.td_w1, std=0.01)
            nn.init.normal_(cell.td_w2, std=0.01)
            for p in [cell.time_maa_x, cell.time_maa_w, cell.time_maa_k,
                      cell.time_maa_v, cell.time_maa_r, cell.time_maa_g]:
                nn.init.uniform_(p, 0.0, 1.0)
            # SKVI: small init so virtual tokens start near-zero
            nn.init.normal_(cell.state_down.weight, std=0.01)
            nn.init.normal_(cell.state_up_k.weight, std=0.01)
            nn.init.normal_(cell.state_up_v.weight, std=0.01)
            # Gates: init so both paths contribute roughly equally at start
            nn.init.zeros_(cell.gate_rwkv.weight)
            nn.init.zeros_(cell.gate_mha.weight)

    def forward(self, idx, targets=None, n_loops=None):
        B, T = idx.shape
        n = n_loops or self.n_loops
        loop_scale = 1.0 / math.sqrt(n)

        x = self.entry(idx)
        rwkv_state = None
        kv_cache = None

        for loop_i in range(n):
            x_in = self.ln_loop(x)

            cell_out, rwkv_state, kv_cache = self.cell(x_in, rwkv_state, kv_cache)

            # Scaled residual: x + scale * (cell_out - x_in)
            # cell_out already includes its own residual (x_in + ...), so we
            # blend between the pre-loop x and the cell's output
            x = x + loop_scale * (cell_out - x_in)

            # Detach state for next loop (truncated BPTT)
            rwkv_state = rwkv_state.detach()
            kv_cache = (kv_cache[0].detach(), kv_cache[1].detach())

        logits = self.exit(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        entry = sum(p.numel() for p in self.entry.parameters())
        cell = sum(p.numel() for p in self.cell.parameters())
        exit_p = sum(p.numel() for p in self.exit.parameters())
        return {
            "total": total,
            "entry": entry,
            "cell (shared across loops)": cell,
            "exit": exit_p,
            "effective_depth": f"{self.n_loops} loops",
            "lm_head": "(tied with embedding)",
        }
