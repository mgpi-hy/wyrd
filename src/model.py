"""
Triblock: RWKV-6 → MHA → FFN three-sublayer transformer architecture.

Each layer applies three sublayers with pre-norm residual connections:
  1. RWKV-6 time-mixing (linear recurrence, data-dependent decay)
  2. Multi-head attention (standard causal attention)
  3. SwiGLU FFN (nonlinear feature mixing)

The hypothesis: RWKV preprocesses sequential context, MHA handles global
dependencies on enriched representations, FFN does nonlinear mixing.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Parallel Associative Scan (Blelloch-style)
# ---------------------------------------------------------------------------

def _combine(a1, b1, a2, b2):
    """
    Associative combine for linear recurrence: state = a * prev + b.
    Composing (a1,b1) then (a2,b2): result is a2*a1*s + a2*b1 + b2.
    """
    return a2 * a1, a2 * b1 + b2


def _parallel_scan(decays, inputs, initial_state):
    """
    Parallel prefix scan over a sequence of linear recurrence steps.

    Computes all prefix states: state[t] = decay[t] * state[t-1] + input[t]
    in O(T log T) work, O(log T) sequential depth.

    Args:
        decays:  (B, H, T, S, 1) per-timestep multiplicative decay
        inputs:  (B, H, T, S, S) per-timestep additive input (kv outer products)
        initial_state: (B, H, S, S) state before t=0

    Returns:
        states: (B, H, T, S, S) all prefix states (state[0] through state[T-1])
    """
    B, H, T, S, _ = inputs.shape

    # Working copies
    a = decays.clone()          # (B, H, T, S, 1)
    b = inputs.clone()          # (B, H, T, S, S)

    # Incorporate initial state into the first element:
    # state[0] = decay[0] * initial_state + input[0]
    b[:, :, 0] = a[:, :, 0] * initial_state + b[:, :, 0]
    a[:, :, 0] = 0  # no further contribution from anything before initial_state

    # Up-sweep (reduce phase): combine pairs at increasing strides
    # After this, position T-1 holds the total prefix
    saved_a = {}
    saved_b = {}

    stride = 1
    while stride < T:
        # indices: combine (i - stride) into (i) for all valid i
        idx = torch.arange(stride, T, stride * 2, device=a.device)
        if len(idx) == 0:
            break
        left = idx - stride

        # Save originals for down-sweep
        saved_a[stride] = (idx.clone(), a[:, :, idx].clone())
        saved_b[stride] = (idx.clone(), b[:, :, idx].clone())

        a_left = a[:, :, left]
        b_left = b[:, :, left]
        a_right = a[:, :, idx]
        b_right = b[:, :, idx]

        a_new, b_new = _combine(a_left, b_left, a_right, b_right)
        a[:, :, idx] = a_new
        b[:, :, idx] = b_new

        stride *= 2

    # Down-sweep: propagate prefixes back to all positions
    stride = stride // 2
    while stride >= 1:
        idx = torch.arange(stride, T, stride * 2, device=a.device)
        if len(idx) == 0:
            stride //= 2
            continue

        # Positions that need their right child updated
        right = idx + stride
        right = right[right < T]

        if len(right) > 0:
            left = right - stride

            a_left = a[:, :, left]
            b_left = b[:, :, left]
            a_right = a[:, :, right]
            b_right = b[:, :, right]

            a_new, b_new = _combine(a_left, b_left, a_right, b_right)
            a[:, :, right] = a_new
            b[:, :, right] = b_new

        stride //= 2

    # b now contains all prefix states (the 'a' component has been folded in)
    return b


@dataclass
class TriblockConfig:
    vocab_size: int = 82          # char tokenizer for math data
    hidden_dim: int = 320
    n_layers: int = 6
    # RWKV-6 params (matched heads with MHA)
    rwkv_n_heads: int = 10
    rwkv_head_size: int = 32      # rwkv_n_heads * rwkv_head_size must == hidden_dim
    rwkv_lora_rank: int = 16      # rank for mixing LoRA (scaled down for small model)
    rwkv_decay_lora_rank: int = 32
    # MHA params
    mha_n_heads: int = 10         # query heads
    mha_n_kv_heads: int = 0       # KV heads for GQA (0 = same as mha_n_heads)
    stateful_q: bool = False      # if True, MHA Q comes from RWKV output, KV from raw input
    # FFN params
    ffn_mult: float = 2.0         # smaller than standard 4x, as discussed
    ffn_type: str = "swiglu"      # "swiglu", "rwkv_channel", or "hybrid"
    # Training params
    max_seq_len: int = 256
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


# ---------------------------------------------------------------------------
# RWKV-6 Time-Mixing Sublayer
# ---------------------------------------------------------------------------

class RWKV6TimeMixing(nn.Module):
    """
    RWKV-6 time-mixing with data-dependent decay.

    Core mechanism: linear recurrence over key-value outer products with
    learned, input-dependent exponential decay. No quadratic attention cost.

    State: (B, H, S, S) matrix per layer, updated each token.
    """

    def __init__(self, config: TriblockConfig):
        super().__init__()
        assert config.rwkv_attn_dim == config.hidden_dim, f"rwkv_attn_dim ({config.rwkv_attn_dim}) must equal hidden_dim ({config.hidden_dim})"
        D = config.hidden_dim
        A = config.rwkv_attn_dim
        H = config.rwkv_n_heads
        S = config.rwkv_head_size
        R = config.rwkv_lora_rank
        DR = config.rwkv_decay_lora_rank

        # Token shift lerp parameters (static base)
        self.time_maa_x = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_w = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_k = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_v = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_r = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_g = nn.Parameter(torch.zeros(1, 1, D))

        # Data-dependent mixing LoRA
        self.time_maa_w1 = nn.Parameter(torch.zeros(D, R * 5))
        self.time_maa_w2 = nn.Parameter(torch.zeros(5, R, D))

        # Decay parameters
        self.time_decay = nn.Parameter(torch.zeros(1, 1, A))  # base decay (log-log space)
        self.td_w1 = nn.Parameter(torch.zeros(D, DR))
        self.td_w2 = nn.Parameter(torch.zeros(DR, A))

        # Current-token bonus
        self.time_faaaa = nn.Parameter(torch.zeros(H, S))

        # Linear projections
        self.W_r = nn.Linear(D, A, bias=False)
        self.W_k = nn.Linear(D, A, bias=False)
        self.W_v = nn.Linear(D, A, bias=False)
        self.W_g = nn.Linear(D, A, bias=False)
        self.W_o = nn.Linear(A, D, bias=False)

        # Group norm on WKV output (one group per head)
        self.ln_x = nn.GroupNorm(num_groups=H, num_channels=A, eps=64e-5)

        self.H = H
        self.S = S
        self.A = A

    def forward(self, x, state=None):
        """
        x: (B, T, D)
        state: (B, H, S, S) or None
        Returns: (B, T, D), updated_state
        """
        B, T, D = x.shape
        H, S, A = self.H, self.S, self.A

        if state is None:
            state = torch.zeros(B, H, S, S, dtype=torch.float32, device=x.device)

        # --- Token shift ---
        # Shift x right by 1, zero-pad at position 0
        x_shifted = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        xx = x_shifted - x

        # --- Data-dependent mixing via LoRA ---
        xxx = x + xx * self.time_maa_x                          # (B, T, D)
        xxx = torch.tanh(xxx @ self.time_maa_w1)                # (B, T, R*5)
        R5 = self.time_maa_w1.shape[1] // 5
        xxx = xxx.view(B * T, 5, R5).transpose(0, 1)           # (5, B*T, R)
        xxx = torch.bmm(xxx, self.time_maa_w2)                  # (5, B*T, D)
        xxx = xxx.view(5, B, T, D)
        mw, mk, mv, mr, mg = xxx.unbind(dim=0)

        # --- Per-projection interpolation ---
        xw = x + xx * (self.time_maa_w + mw)
        xk = x + xx * (self.time_maa_k + mk)
        xv = x + xx * (self.time_maa_v + mv)
        xr = x + xx * (self.time_maa_r + mr)
        xg = x + xx * (self.time_maa_g + mg)

        # --- Linear projections ---
        r = self.W_r(xr)                                        # (B, T, A)
        k = self.W_k(xk)
        v = self.W_v(xv)
        g = F.silu(self.W_g(xg))
        g = g.float()

        # --- Data-dependent decay ---
        d = torch.tanh(xw @ self.td_w1) @ self.td_w2            # (B, T, A)
        w_raw = self.time_decay + d                              # (B, T, A)

        # --- WKV-6 recurrence (pure PyTorch, sequential) ---
        out, state = self._wkv6(r, k, v, w_raw, state)

        # --- Group norm + gate + output projection ---
        out = self.ln_x(out.reshape(B * T, A)).reshape(B, T, A)
        out = out * g
        out = self.W_o(out)

        return out, state

    def _wkv6(self, r, k, v, w_raw, state):
        """Parallel-scan WKV-6. O(log T) depth instead of O(T) sequential."""
        B, T, A = r.shape
        H, S = self.H, self.S

        # Reshape to heads
        r = r.float().view(B, T, H, S).transpose(1, 2)          # (B, H, T, S)
        k = k.float().view(B, T, H, S).transpose(1, 2)          # (B, H, T, S)
        v = v.float().view(B, T, H, S).transpose(1, 2)          # (B, H, T, S)

        # Decay: double-exp maps to (0, 1)
        w = torch.exp(-torch.exp(w_raw.float()))                 # (B, T, A)
        w = w.view(B, T, H, S).permute(0, 2, 1, 3)             # (B, H, T, S)

        u = self.time_faaaa.float().reshape(H, S, 1)            # (H, S, 1)

        # Build per-timestep (decay, input) pairs for the recurrence:
        #   state[t] = w[t] * state[t-1] + kv[t]
        # Each element is (a_t, b_t) where a=decay, b=kv outer product
        kv = k.unsqueeze(-1) * v.unsqueeze(-2)                  # (B, H, T, S, S)
        w_exp = w.unsqueeze(-1)                                  # (B, H, T, S, 1) - broadcast over last S

        # Incorporate initial state: prepend it as element 0
        # a_0 = 0 (no prior state to decay), b_0 = initial_state
        state = state.float()

        # Parallel associative scan over T steps
        all_states = _parallel_scan(w_exp, kv, state)            # (B, H, T, S, S)

        # Compute output: out[t] = r[t] @ (u * kv[t] + state[t-1])
        # state[t-1] is all_states shifted right by 1, with initial state at position 0
        prev_states = torch.cat([
            state.unsqueeze(2),                                  # (B, H, 1, S, S)
            all_states[:, :, :-1],                               # (B, H, T-1, S, S)
        ], dim=2)                                                # (B, H, T, S, S)

        # r[t] @ (u * kv[t] + prev_state[t])
        bonus = u.unsqueeze(0).unsqueeze(2) * kv                 # (B, H, T, S, S)
        combined = bonus + prev_states                           # (B, H, T, S, S)
        out = torch.einsum('bhts,bhtsd->bhtd', r, combined)     # (B, H, T, S)

        # Final state for next call
        final_state = all_states[:, :, -1]                       # (B, H, S, S)

        return out.reshape(B, T, A), final_state

    def _wkv6_sequential(self, r, k, v, w_raw, state):
        """Pure PyTorch WKV-6 recurrence. Slow but correct. Kept for validation."""
        B, T, A = r.shape
        H, S = self.H, self.S

        r = r.float().view(B, T, H, S).transpose(1, 2)
        k = k.float().view(B, T, H, S).transpose(1, 2)
        v = v.float().view(B, T, H, S).transpose(1, 2)

        w = torch.exp(-torch.exp(w_raw.float()))
        w = w.view(B, T, H, S).permute(0, 2, 3, 1)

        u = self.time_faaaa.float().reshape(H, S, 1)

        out = torch.zeros(B, T, H, S, dtype=torch.float32, device=r.device)
        state = state.float()

        for t in range(T):
            r_t = r[:, :, t:t+1, :]
            k_t = k[:, :, t:t+1, :].transpose(-2, -1)
            v_t = v[:, :, t:t+1, :]
            w_t = w[:, :, :, t:t+1]

            kv = k_t @ v_t
            out[:, t] = (r_t @ (u * kv + state)).squeeze(2)
            state = kv + w_t * state

        return out.reshape(B, T, A), state


# ---------------------------------------------------------------------------
# Standard Multi-Head Attention Sublayer
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """
    Causal multi-head attention with optional GQA and split Q/KV inputs.

    When split_qkv=False (default): standard MHA, single input for Q/K/V.
    When split_qkv=True: Q and KV come from separate inputs (for stateful Q injection).
    GQA: n_kv_heads < n_heads reduces KV memory; KV heads are repeated to match Q heads.
    """

    def __init__(self, config: TriblockConfig, split_qkv: bool = False):
        super().__init__()
        D = config.hidden_dim
        H = config.mha_n_heads
        self.H = H
        self.head_dim = D // H
        assert D % H == 0

        self.split_qkv = split_qkv

        # GQA setup
        n_kv = config.mha_n_kv_heads if config.mha_n_kv_heads > 0 else H
        self.n_kv_heads = n_kv
        assert H % n_kv == 0, f"n_heads ({H}) must be divisible by n_kv_heads ({n_kv})"
        self.n_groups = H // n_kv
        kv_dim = n_kv * self.head_dim

        if split_qkv:
            # Separate projections: Q from one input, KV from another
            self.W_q = nn.Linear(D, D, bias=False)
            self.W_k = nn.Linear(D, kv_dim, bias=False)
            self.W_v = nn.Linear(D, kv_dim, bias=False)
        else:
            # Fused projection when Q and KV come from same input
            self.W_q = nn.Linear(D, D, bias=False)
            self.W_k = nn.Linear(D, kv_dim, bias=False)
            self.W_v = nn.Linear(D, kv_dim, bias=False)

        self.W_o = nn.Linear(D, D, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, kv_input=None):
        """
        x: (B, T, D) - input for Q (and KV if kv_input is None)
        kv_input: (B, T, D) or None - separate KV source for stateful Q mode
        """
        B, T, D = x.shape
        H = self.H
        hd = self.head_dim

        kv_src = kv_input if (self.split_qkv and kv_input is not None) else x

        q = self.W_q(x).view(B, T, H, hd).transpose(1, 2)
        k = self.W_k(kv_src).view(B, T, self.n_kv_heads, hd).transpose(1, 2)
        v = self.W_v(kv_src).view(B, T, self.n_kv_heads, hd).transpose(1, 2)

        # GQA: expand KV heads to match Q heads
        if self.n_groups > 1:
            k = k.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1).reshape(B, H, T, hd)
            v = v.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1).reshape(B, H, T, hd)

        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.W_o(out)


# ---------------------------------------------------------------------------
# SwiGLU FFN Sublayer
# ---------------------------------------------------------------------------

class SwiGLUFFN(nn.Module):
    """SwiGLU feedforward: gate * up, then down-project."""

    def __init__(self, config: TriblockConfig):
        super().__init__()
        D = config.hidden_dim
        F_dim = config.ffn_dim

        self.W_gate = nn.Linear(D, F_dim, bias=False)
        self.W_up = nn.Linear(D, F_dim, bias=False)
        self.W_down = nn.Linear(F_dim, D, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """x: (B, T, D) -> (B, T, D)"""
        return self.W_down(self.dropout(F.silu(self.W_gate(x)) * self.W_up(x)))


class RWKV6ChannelMixing(nn.Module):
    """
    RWKV-6 channel-mixing (FFN replacement).

    Differs from SwiGLU: squared ReLU activation, sigmoid receptance gate,
    and token shift (blends current + previous token before projection).
    """

    def __init__(self, config: TriblockConfig):
        super().__init__()
        D = config.hidden_dim
        F_dim = config.ffn_dim

        self.time_maa_k = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_r = nn.Parameter(torch.zeros(1, 1, D))

        self.W_k = nn.Linear(D, F_dim, bias=False)
        self.W_v = nn.Linear(F_dim, D, bias=False)
        self.W_r = nn.Linear(D, D, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """x: (B, T, D) -> (B, T, D)"""
        x_shifted = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        xx = x_shifted - x

        xk = x + xx * self.time_maa_k
        xr = x + xx * self.time_maa_r

        k = torch.relu(self.W_k(xk)) ** 2   # squared ReLU
        kv = self.W_v(k)
        r = torch.sigmoid(self.W_r(xr))      # receptance gate

        return r * self.dropout(kv)


class HybridFFN(nn.Module):
    """
    Hybrid FFN: SwiGLU feature creation + channel-mixing's token shift and receptance gate.

    Combines the best of both:
    - Token shift from channel-mixing: sequential context in the FFN
    - SwiGLU gated projection: expressive feature creation (not squared ReLU)
    - Receptance gate from channel-mixing: selective output suppression

    The token shift operates on the post-RWKV, post-MHA representation,
    giving the FFN a 1-token lookback on already-processed features.
    The receptance gate lets the model learn which FFN outputs to pass
    back to the residual stream.
    """

    def __init__(self, config: TriblockConfig):
        super().__init__()
        D = config.hidden_dim
        F_dim = config.ffn_dim

        # Token shift lerp (from channel-mixing)
        self.time_maa_k = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_r = nn.Parameter(torch.zeros(1, 1, D))

        # SwiGLU core (feature creation)
        self.W_gate = nn.Linear(D, F_dim, bias=False)
        self.W_up = nn.Linear(D, F_dim, bias=False)
        self.W_down = nn.Linear(F_dim, D, bias=False)

        # Receptance gate (from channel-mixing)
        self.W_r = nn.Linear(D, D, bias=False)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """x: (B, T, D) -> (B, T, D)"""
        x_shifted = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        xx = x_shifted - x

        # Separate token-shifted inputs for main path and gate
        xk = x + xx * self.time_maa_k
        xr = x + xx * self.time_maa_r

        # SwiGLU feature creation on shifted input
        out = self.W_down(self.dropout(F.silu(self.W_gate(xk)) * self.W_up(xk)))

        # Receptance gate decides what passes to residual
        r = torch.sigmoid(self.W_r(xr))

        return r * out


def make_ffn(config: TriblockConfig):
    """Factory: returns the configured FFN type."""
    if config.ffn_type == "rwkv_channel":
        return RWKV6ChannelMixing(config)
    if config.ffn_type == "hybrid":
        return HybridFFN(config)
    return SwiGLUFFN(config)


# ---------------------------------------------------------------------------
# One-Pull RWKV (with GLU output to absorb FFN)
# ---------------------------------------------------------------------------

class OnePullRWKV(nn.Module):
    """
    RWKV-6 time-mixing with GLU-augmented output projection.

    Same recurrence as RWKV6TimeMixing, but the output path replaces
    the separate FFN sublayer: group_norm -> SwiGLU expand -> project down.
    This gives the recurrence output channel-mixing capacity.
    """

    def __init__(self, config: TriblockConfig):
        super().__init__()
        assert config.rwkv_attn_dim == config.hidden_dim
        D = config.hidden_dim
        A = config.rwkv_attn_dim
        H = config.rwkv_n_heads
        S = config.rwkv_head_size
        R = config.rwkv_lora_rank
        DR = config.rwkv_decay_lora_rank
        F_dim = config.ffn_dim

        # Token shift lerp parameters (same as standard RWKV-6)
        self.time_maa_x = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_w = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_k = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_v = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_r = nn.Parameter(torch.zeros(1, 1, D))
        self.time_maa_g = nn.Parameter(torch.zeros(1, 1, D))

        # Data-dependent mixing LoRA
        self.time_maa_w1 = nn.Parameter(torch.zeros(D, R * 5))
        self.time_maa_w2 = nn.Parameter(torch.zeros(5, R, D))

        # Decay parameters
        self.time_decay = nn.Parameter(torch.zeros(1, 1, A))
        self.td_w1 = nn.Parameter(torch.zeros(D, DR))
        self.td_w2 = nn.Parameter(torch.zeros(DR, A))

        # Current-token bonus
        self.time_faaaa = nn.Parameter(torch.zeros(H, S))

        # Linear projections (RWKV internals)
        self.W_r = nn.Linear(D, A, bias=False)
        self.W_k = nn.Linear(D, A, bias=False)
        self.W_v = nn.Linear(D, A, bias=False)
        self.W_g = nn.Linear(D, A, bias=False)

        # Group norm on WKV output
        self.ln_x = nn.GroupNorm(num_groups=H, num_channels=A, eps=64e-5)

        # Output path (absorbs FFN) - selected by ffn_type
        self.output_mode = config.ffn_type
        if config.ffn_type == "rwkv_channel":
            # Channel-mixing output: token shift + squared ReLU + receptance gate
            self.cm_time_maa_k = nn.Parameter(torch.zeros(1, 1, A))
            self.cm_time_maa_r = nn.Parameter(torch.zeros(1, 1, A))
            self.cm_W_k = nn.Linear(A, F_dim, bias=False)
            self.cm_W_v = nn.Linear(F_dim, D, bias=False)
            self.cm_W_r = nn.Linear(A, D, bias=False)
        else:
            # SwiGLU output: A -> F_dim (gated) -> D
            self.W_gate = nn.Linear(A, F_dim, bias=False)
            self.W_up = nn.Linear(A, F_dim, bias=False)
            self.W_down = nn.Linear(F_dim, D, bias=False)

        self.H = H
        self.S = S
        self.A = A

    def forward(self, x, state=None):
        """
        x: (B, T, D)
        state: (B, H, S, S) or None
        Returns: y_rwkv (B, T, D), updated_state
        """
        B, T, D = x.shape
        H, S, A = self.H, self.S, self.A

        if state is None:
            state = torch.zeros(B, H, S, S, dtype=torch.float32, device=x.device)

        # Token shift
        x_shifted = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        xx = x_shifted - x

        # Data-dependent mixing via LoRA
        xxx = x + xx * self.time_maa_x
        xxx = torch.tanh(xxx @ self.time_maa_w1)
        R5 = self.time_maa_w1.shape[1] // 5
        xxx = xxx.view(B * T, 5, R5).transpose(0, 1)
        xxx = torch.bmm(xxx, self.time_maa_w2)
        xxx = xxx.view(5, B, T, D)
        mw, mk, mv, mr, mg = xxx.unbind(dim=0)

        xw = x + xx * (self.time_maa_w + mw)
        xk = x + xx * (self.time_maa_k + mk)
        xv = x + xx * (self.time_maa_v + mv)
        xr = x + xx * (self.time_maa_r + mr)
        xg = x + xx * (self.time_maa_g + mg)

        r = self.W_r(xr)
        k = self.W_k(xk)
        v = self.W_v(xv)
        g = F.silu(self.W_g(xg)).float()

        d = torch.tanh(xw @ self.td_w1) @ self.td_w2
        w_raw = self.time_decay + d

        out, state = self._wkv6(r, k, v, w_raw, state)

        # Group norm + gate (same as standard RWKV)
        out = self.ln_x(out.reshape(B * T, A)).reshape(B, T, A)
        out = out * g

        # Output path (replaces FFN)
        if self.output_mode == "rwkv_channel":
            # Channel-mixing: token shift on RWKV output, squared ReLU, receptance gate
            out_shifted = F.pad(out[:, :-1, :], (0, 0, 1, 0))
            oxx = out_shifted - out
            ok = out + oxx * self.cm_time_maa_k
            orr = out + oxx * self.cm_time_maa_r
            out = torch.sigmoid(self.cm_W_r(orr)) * self.cm_W_v(torch.relu(self.cm_W_k(ok)) ** 2)
        else:
            # SwiGLU
            out = self.W_down(F.silu(self.W_gate(out)) * self.W_up(out))

        return out, state

    def _wkv6(self, r, k, v, w_raw, state):
        """Parallel-scan WKV-6."""
        B, T, A = r.shape
        H, S = self.H, self.S

        r = r.float().view(B, T, H, S).transpose(1, 2)
        k = k.float().view(B, T, H, S).transpose(1, 2)
        v = v.float().view(B, T, H, S).transpose(1, 2)

        w = torch.exp(-torch.exp(w_raw.float()))
        w = w.view(B, T, H, S).permute(0, 2, 1, 3)

        u = self.time_faaaa.float().reshape(H, S, 1)

        kv = k.unsqueeze(-1) * v.unsqueeze(-2)
        w_exp = w.unsqueeze(-1)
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
# Stateful-Query MHA (Q from RWKV output, KV from raw input)
# ---------------------------------------------------------------------------

class StatefulQueryMHA(nn.Module):
    """
    MHA where Q is projected from RWKV output (stateful intent)
    and K/V are projected from the raw normed input (episodic retrieval).

    Supports Grouped Query Attention: n_kv_heads <= n_heads.
    """

    def __init__(self, config: TriblockConfig):
        super().__init__()
        D = config.hidden_dim
        H = config.mha_n_heads
        self.H = H
        self.head_dim = D // H
        assert D % H == 0

        # GQA: 0 means same as n_heads (standard MHA)
        n_kv = config.mha_n_kv_heads if config.mha_n_kv_heads > 0 else H
        self.n_kv_heads = n_kv
        assert H % self.n_kv_heads == 0
        self.n_groups = H // self.n_kv_heads

        # Q from RWKV output
        self.W_q = nn.Linear(D, D, bias=False)
        # K, V from raw normed input
        kv_dim = self.n_kv_heads * self.head_dim
        self.W_k = nn.Linear(D, kv_dim, bias=False)
        self.W_v = nn.Linear(D, kv_dim, bias=False)

        self.W_o = nn.Linear(D, D, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, q_input, kv_input):
        """
        q_input: (B, T, D) - RWKV output (stateful)
        kv_input: (B, T, D) - normed raw input (episodic)
        Returns: (B, T, D)
        """
        B, T, D = q_input.shape
        H = self.H
        hd = self.head_dim

        q = self.W_q(q_input).view(B, T, H, hd).transpose(1, 2)         # (B, H, T, hd)
        k = self.W_k(kv_input).view(B, T, self.n_kv_heads, hd).transpose(1, 2)  # (B, Hkv, T, hd)
        v = self.W_v(kv_input).view(B, T, self.n_kv_heads, hd).transpose(1, 2)

        # GQA: expand KV heads to match Q heads
        if self.n_groups > 1:
            k = k.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1).reshape(B, H, T, hd)
            v = v.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1).reshape(B, H, T, hd)

        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.W_o(out)


# ---------------------------------------------------------------------------
# One-Pull Layer: RWKV(GLU) → Stateful-Q MHA, single residual
# ---------------------------------------------------------------------------

class OnePullLayer(nn.Module):
    """
    One-Pull fused hybrid layer.

    Single LayerNorm, single residual connection:
        x_norm = LayerNorm(x)
        y_rwkv = RWKV_GLU(x_norm)       # working memory + channel mixing
        y_mha  = MHA(Q=y_rwkv, KV=x_norm)  # episodic retrieval with stateful intent
        x_out  = x + Linear_out(y_rwkv + y_mha)
    """

    def __init__(self, config: TriblockConfig):
        super().__init__()
        D = config.hidden_dim

        self.ln = nn.LayerNorm(D)
        self.rwkv = OnePullRWKV(config)
        self.mha = StatefulQueryMHA(config)
        self.W_out = nn.Linear(D, D, bias=False)

    def forward(self, x, rwkv_state=None):
        x_norm = self.ln(x)
        y_rwkv, rwkv_state = self.rwkv(x_norm, rwkv_state)
        y_mha = self.mha(q_input=y_rwkv, kv_input=x_norm)
        x = x + self.W_out(y_rwkv + y_mha)
        return x, rwkv_state


# ---------------------------------------------------------------------------
# One-Pull Model
# ---------------------------------------------------------------------------

class OnePull(nn.Module):
    """
    One-Pull language model.

    Stack of OnePullLayers: each fuses RWKV(GLU) + stateful-Q MHA
    into a single-residual block.
    """

    def __init__(self, config: TriblockConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_dim)
        self.drop = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList([OnePullLayer(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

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
        for layer in self.layers:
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

        for layer in self.layers:
            x, _ = layer(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        emb = sum(p.numel() for p in self.tok_emb.parameters())
        rwkv_total = 0
        mha_total = 0
        for layer in self.layers:
            rwkv_total += sum(p.numel() for p in layer.rwkv.parameters())
            mha_total += sum(p.numel() for p in layer.mha.parameters())
            mha_total += sum(p.numel() for p in layer.ln.parameters())
            mha_total += sum(p.numel() for p in layer.W_out.parameters())
        ln_f = sum(p.numel() for p in self.ln_f.parameters())

        return {
            "total": total,
            "embedding": emb,
            "rwkv_glu_total": rwkv_total,
            "mha_plus_out_total": mha_total,
            "ln_final": ln_f,
            "lm_head": "(tied with embedding)",
        }


# ---------------------------------------------------------------------------
# Triblock Layer (RWKV-6 → MHA → FFN)
# ---------------------------------------------------------------------------

class TriblockLayer(nn.Module):
    """
    One layer of the triblock architecture.

    Pre-norm residual connections:
        x = x + RWKV6(LayerNorm(x))
        x = x + MHA(LayerNorm(x))        # or MHA(Q=post_rwkv, KV=pre_rwkv) if stateful_q
        x = x + FFN(LayerNorm(x))
    """

    def __init__(self, config: TriblockConfig):
        super().__init__()
        D = config.hidden_dim
        self.stateful_q = config.stateful_q

        self.ln_rwkv = nn.LayerNorm(D)
        self.rwkv = RWKV6TimeMixing(config)

        self.ln_mha = nn.LayerNorm(D)
        self.mha = MultiHeadAttention(config, split_qkv=config.stateful_q)

        self.ln_ffn = nn.LayerNorm(D)
        self.ffn = make_ffn(config)

    def forward(self, x, rwkv_state=None):
        """
        x: (B, T, D)
        rwkv_state: (B, H, S, S) or None
        Returns: (B, T, D), updated_rwkv_state
        """
        # Sublayer 1: RWKV-6 sequential preprocessing
        x_pre_rwkv = self.ln_rwkv(x)
        rwkv_out, rwkv_state = self.rwkv(x_pre_rwkv, rwkv_state)
        x = x + rwkv_out

        # Sublayer 2: Multi-head attention (global)
        if self.stateful_q:
            # Q from post-RWKV (stateful intent), KV from pre-RWKV (raw input)
            x = x + self.mha(self.ln_mha(x), kv_input=x_pre_rwkv)
        else:
            x = x + self.mha(self.ln_mha(x))

        # Sublayer 3: FFN (nonlinear mixing)
        x = x + self.ffn(self.ln_ffn(x))

        return x, rwkv_state


# ---------------------------------------------------------------------------
# Triblock Model
# ---------------------------------------------------------------------------

class Triblock(nn.Module):
    """
    Full triblock language model.

    Stack of TriblockLayers with token + position embeddings and final LM head.
    """

    def __init__(self, config: TriblockConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_dim)
        self.drop = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList([TriblockLayer(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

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
        """RWKV-specific initialization for decay and mixing parameters."""
        for layer in self.layers:
            rwkv = layer.rwkv
            # Initialize base decay to reasonable range
            # log-log space: time_decay ~ -5 means w = exp(-exp(-5)) ≈ 0.993 (slow decay)
            with torch.no_grad():
                nn.init.uniform_(rwkv.time_decay, -5.0, -3.0)
                nn.init.uniform_(rwkv.time_faaaa, -0.5, 0.5)
                # Mixing LoRA: small init
                nn.init.normal_(rwkv.time_maa_w1, std=0.01)
                nn.init.normal_(rwkv.time_maa_w2, std=0.01)
                nn.init.normal_(rwkv.td_w1, std=0.01)
                nn.init.normal_(rwkv.td_w2, std=0.01)
                # Mixing bases: spread across [0, 1] range
                for p in [rwkv.time_maa_x, rwkv.time_maa_w, rwkv.time_maa_k,
                          rwkv.time_maa_v, rwkv.time_maa_r, rwkv.time_maa_g]:
                    nn.init.uniform_(p, 0.0, 1.0)

    def forward(self, idx, targets=None):
        """
        idx: (B, T) token indices
        targets: (B, T) target token indices, or None
        Returns: logits (B, T, V), loss or None
        """
        B, T = idx.shape
        device = idx.device

        pos = torch.arange(0, T, dtype=torch.long, device=device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        for layer in self.layers:
            x, _ = layer(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    def count_params(self):
        """Count total and per-component parameters."""
        total = sum(p.numel() for p in self.parameters())
        emb = sum(p.numel() for p in self.tok_emb.parameters())
        rwkv_total = 0
        mha_total = 0
        ffn_total = 0
        for layer in self.layers:
            rwkv_total += sum(p.numel() for p in layer.rwkv.parameters())
            rwkv_total += sum(p.numel() for p in layer.ln_rwkv.parameters())
            mha_total += sum(p.numel() for p in layer.mha.parameters())
            mha_total += sum(p.numel() for p in layer.ln_mha.parameters())
            ffn_total += sum(p.numel() for p in layer.ffn.parameters())
            ffn_total += sum(p.numel() for p in layer.ln_ffn.parameters())
        ln_f = sum(p.numel() for p in self.ln_f.parameters())

        return {
            "total": total,
            "embedding": emb,
            "rwkv_total": rwkv_total,
            "mha_total": mha_total,
            "ffn_total": ffn_total,
            "ln_final": ln_f,
            "lm_head": "(tied with embedding)",
        }


# ---------------------------------------------------------------------------
# Baseline: Standard Transformer (same param budget, for comparison)
# ---------------------------------------------------------------------------

class BaselineTransformerLayer(nn.Module):
    """Standard MHA + FFN two-sublayer transformer for ablation comparison."""

    def __init__(self, config: TriblockConfig):
        super().__init__()
        D = config.hidden_dim
        self.ln_mha = nn.LayerNorm(D)
        self.mha = MultiHeadAttention(config)
        self.ln_ffn = nn.LayerNorm(D)
        # Larger FFN to match triblock param count
        self.ffn = SwiGLUFFN(config)

    def forward(self, x):
        x = x + self.mha(self.ln_mha(x))
        x = x + self.ffn(self.ln_ffn(x))
        return x


class BaselineTransformer(nn.Module):
    """Standard transformer baseline for fair comparison."""

    def __init__(self, config: TriblockConfig, n_layers=None):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_dim)
        self.drop = nn.Dropout(config.dropout)

        # More layers to roughly match param count
        self.n_layers = n_layers or config.n_layers
        self.layers = nn.ModuleList([BaselineTransformerLayer(config) for _ in range(self.n_layers)])
        self.ln_f = nn.LayerNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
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
        for layer in self.layers:
            x = layer(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def count_params(self):
        return {"total": sum(p.numel() for p in self.parameters())}


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    config = TriblockConfig()
    model = Triblock(config)
    onepull = OnePull(config)
    baseline = BaselineTransformer(config, n_layers=9)

    print("=== Triblock (Pick) ===")
    counts = model.count_params()
    for k, v in counts.items():
        if isinstance(v, int):
            print(f"  {k}: {v:,}")
        else:
            print(f"  {k}: {v}")

    print(f"\n=== One-Pull ===")
    op_counts = onepull.count_params()
    for k, v in op_counts.items():
        if isinstance(v, int):
            print(f"  {k}: {v:,}")
        else:
            print(f"  {k}: {v}")

    print(f"\n=== Baseline Transformer ({baseline.n_layers} layers) ===")
    baseline_counts = baseline.count_params()
    for k, v in baseline_counts.items():
        print(f"  {k}: {v:,}")

    # Forward pass test
    x = torch.randint(0, config.vocab_size, (2, 128))
    logits, loss = model(x, targets=x)
    print(f"\nTriblock forward pass: logits {logits.shape}, loss {loss.item():.4f}")

    logits_op, loss_op = onepull(x, targets=x)
    print(f"One-Pull forward pass: logits {logits_op.shape}, loss {loss_op.item():.4f}")

    logits_b, loss_b = baseline(x, targets=x)
    print(f"Baseline forward pass: logits {logits_b.shape}, loss {loss_b.item():.4f}")
