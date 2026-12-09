"""Pure PyTorch mathematical reference implementations for KDA (Kimi Delta Attention).

Provides exact FP32-compute ground-truth references for all 6 KDA operators
(Prefill Conv1D, Chunkwise Prefill, Fused Decode, RecoverSSM Verify/Deferred,
RecoverSSM Multi-Layer Commit, and State Copy), enforcing the unified `laoyaoInfer`
dual-slot zero-copy COW and slot-0 padding sink contracts:

- `ssm_state`: `[num_slots, H, V=128, K=128]` (`float32` or `bfloat16`), `K` innermost.
- `conv_state`:
  - `"SD"` (default): `[num_slots, state_len, 3*H*128]` (`bfloat16` or `float32`)
  - `"DS"`:           `[num_slots, 3*H*128, state_len]` (`bfloat16` or `float32`)
- `conv_weight`: `[3*H*128, 4]` (`float32`), shared across Prefill, Decode, and Verify.
- Slot-0 / negative slot semantics:
  - `in_slot <= 0` or `has_initial_state[i] == False` -> zero initial state (never reads slot 0).
  - `out_slot <= 0` -> skip writing state/conv (and zero `out` for Decode/Verify).
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F

KDA_HEAD_DIM: int = 128
KDA_CONV_WIDTH: int = 4
KDA_L2NORM_EPS: float = 1e-6


def _l2norm_fp32(x: torch.Tensor, eps: float = KDA_L2NORM_EPS) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def kda_gate_ref(
    raw_g: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: Optional[float] = -5.0,
) -> torch.Tensor:
    """Compute FP32 per-channel KDA log-decay `g` (<= 0).

    - Bounded (Kimi K3.1 Pro, `lower_bound < 0`): `g = lower_bound * sigmoid(exp(A_log) * (raw_g + dt_bias))`
    - Unbounded (legacy Kimi-Linear, `lower_bound is None`): `g = -exp(A_log) * softplus(raw_g + dt_bias)`
    """
    h = a_log.numel()
    a = torch.exp(a_log.float().view(*([1] * (raw_g.ndim - 2)), h, 1))
    bias = dt_bias.float().view(*([1] * (raw_g.ndim - 2)), h, -1)
    s = raw_g.float() + bias
    if lower_bound is not None:
        return float(lower_bound) * torch.sigmoid(a * s)
    return -a * F.softplus(s, beta=1.0, threshold=20.0)


def _conv_read_3(
    conv_state: torch.Tensor,
    slot: int,
    start_tap: int,
    conv_layout: str,
) -> torch.Tensor:
    """Return `[3, C]` FP32 history taps starting at `start_tap`."""
    if conv_layout == "SD":
        return conv_state[slot, start_tap : start_tap + 3, :].float()
    return conv_state[slot, :, start_tap : start_tap + 3].transpose(0, 1).float()


def _conv_write_window(
    conv_state: torch.Tensor,
    slot: int,
    window: torch.Tensor,
    conv_layout: str,
) -> None:
    """Write `[L, C]` window into `conv_state[slot, :L, :]` (SD) or `[slot, :, :L]` (DS)."""
    w_cast = window.to(conv_state.dtype)
    length = w_cast.shape[0]
    if conv_layout == "SD":
        conv_state[slot, :length, :].copy_(w_cast)
    else:
        conv_state[slot, :, :length].copy_(w_cast.transpose(0, 1))


def kda_causal_conv1d_prefill_ref(
    qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out_state_indices: torch.Tensor,
    *,
    in_state_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    conv_layout: str = "SD",
    checkpoint_offsets: Optional[torch.Tensor] = None,
    checkpoint_state_indices: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference 1-launch packed QKV varlen depthwise causal Conv1D (`d_conv=4`).

    Args:
        qkv: `[T, 3 * D_proj]` BF16 (may be row-strided slice of wider `in_proj` output).
        conv_weight: `[3 * D_proj, 4]` FP32 (or `[3 * D_proj, 1, 4]`).
        conv_state: `[num_slots, >=3, 3*D_proj]` (SD) or `[num_slots, 3*D_proj, >=3]` (DS), BF16/FP32.
        cu_seqlens: `[N + 1]` int32 cumulative sequence lengths.
        out_state_indices: `[N]` int32 destination slots (`<= 0` skips state write).
        in_state_indices: Optional `[N]` int32 source slots (defaults to `out_state_indices`; `<= 0` -> zero init).
        has_initial_state: Optional `[N]` bool mask (`False` -> zero init even if `in_slot > 0`).
        bias: Optional `[3 * D_proj]` FP32.
        activation: `"silu"`, `"none"`, or `None`.
        conv_layout: `"SD"` or `"DS"`.
        checkpoint_offsets: Optional `[N]` int32 1-based token count from seq start (`<= 0` or `> seqlen` skips).
        checkpoint_state_indices: Optional `[N]` int32 checkpoint destination slots (`<= 0` skips).

    Returns:
        `(q, k, v)` each contiguous `[T, D_proj]` in `qkv.dtype`, updating `conv_state` in place.
    """
    if (checkpoint_offsets is None) != (checkpoint_state_indices is None):
        raise ValueError(
            "kda_causal_conv1d_prefill_ref: checkpoint_offsets and checkpoint_state_indices "
            "must both be provided or both None"
        )
    t_total, dim3 = qkv.shape
    assert dim3 % 3 == 0
    d_proj = dim3 // 3
    w = conv_weight.reshape(dim3, 4).float()
    b = bias.float() if bias is not None else None
    out = torch.zeros((t_total, dim3), dtype=qkv.dtype, device=qkv.device)
    n_seqs = cu_seqlens.numel() - 1

    for i in range(n_seqs):
        bos = int(cu_seqlens[i].item())
        eos = int(cu_seqlens[i + 1].item())
        out_slot = int(out_state_indices[i].item())
        in_slot = int(in_state_indices[i].item()) if in_state_indices is not None else out_slot
        use_init = (in_slot > 0) and (
            True if has_initial_state is None else bool(has_initial_state[i].item())
        )
        ckpt_off = int(checkpoint_offsets[i].item()) if checkpoint_offsets is not None else 0
        ckpt_slot = (
            int(checkpoint_state_indices[i].item())
            if checkpoint_state_indices is not None
            else 0
        )
        seqlen = eos - bos
        if seqlen <= 0:
            continue

        if use_init:
            hist = _conv_read_3(conv_state, in_slot, 0, conv_layout)  # [3, dim3] fp32
        else:
            hist = torch.zeros((3, dim3), dtype=torch.float32, device=qkv.device)

        x_seq = qkv[bos:eos].float()  # [seqlen, dim3]
        padded = torch.cat([hist, x_seq], dim=0)  # [seqlen + 3, dim3]

        y = (
            padded[0:seqlen] * w[:, 0]
            + padded[1 : seqlen + 1] * w[:, 1]
            + padded[2 : seqlen + 2] * w[:, 2]
            + padded[3 : seqlen + 3] * w[:, 3]
        )
        if b is not None:
            y = y + b
        if activation == "silu":
            y = F.silu(y)
        out[bos:eos].copy_(y.to(qkv.dtype))

        if ckpt_slot > 0 and 0 < ckpt_off <= seqlen:
            _conv_write_window(conv_state, ckpt_slot, padded[ckpt_off : ckpt_off + 3], conv_layout)
        if out_slot > 0:
            _conv_write_window(conv_state, out_slot, padded[seqlen : seqlen + 3], conv_layout)

    q, k, v = out.split(d_proj, dim=-1)
    return q.contiguous(), k.contiguous(), v.contiguous()


def kda_chunk_prefill_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: Optional[torch.Tensor],
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out_state_indices: torch.Tensor,
    *,
    f_a: Optional[torch.Tensor] = None,
    f_b_weight: Optional[torch.Tensor] = None,
    in_state_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = -5.0,
    scale: Optional[float] = None,
    checkpoint_offsets: Optional[torch.Tensor] = None,
    checkpoint_state_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference exact FP32 step-by-step KDA prefill recurrence (ground truth for Chunkwise WY).

    Args:
        q, k, v: `[T, H, 128]` BF16 (raw pre-L2norm `q, k`).
        raw_g: Optional `[T, H, 128]` BF16 raw pre-gate input (mutually exclusive with `f_a` + `f_b_weight`).
        raw_beta: `[T, H]` BF16 (raw pre-sigmoid logits).
        a_log: `[H]` FP32; `dt_bias`: `[H, 128]` (or `[H*128]`) FP32.
        ssm_state: `[num_slots, H, 128, 128]` (`V=128, K=128`), FP32 or BF16.
        cu_seqlens: `[N + 1]` int32.
        out_state_indices: `[N]` int32 (`<= 0` skips final state write).
        f_a: Optional `[T, 128]` BF16; `f_b_weight`: Optional `[H * 128, 128]` BF16.
        in_state_indices: Optional `[N]` int32 (defaults to `out_state_indices`; `<= 0` -> zero init).
        has_initial_state: Optional `[N]` bool mask (`False` -> zero init).
        lower_bound: `-5.0` (bounded K3 gate) or `None` (unbounded softplus).
        scale: Query scale (defaults to `128 ** -0.5`).
        checkpoint_offsets: Optional `[N]` int32 token offset from seq start (`0` = no snapshot).
        checkpoint_state_indices: Optional `[N]` int32 snapshot slot (`<= 0` skips snapshot write).

    Returns:
        `out`: `[T, H, 128]` BF16, updating `ssm_state` at `out_state_indices` and `checkpoint_state_indices`.
    """
    t_total, h, d = q.shape
    assert d == KDA_HEAD_DIM
    has_raw_g = raw_g is not None
    has_fb = (f_a is not None) or (f_b_weight is not None)
    if has_raw_g == has_fb:
        raise ValueError("kda_chunk_prefill_ref: specify exactly one of `raw_g` OR `(f_a, f_b_weight)`")
    if raw_g is None:
        if f_a is None or f_b_weight is None:
            raise ValueError("kda_chunk_prefill_ref: both f_a and f_b_weight are required when raw_g is None")
        g_in = (f_a.float() @ f_b_weight.float().t()).to(torch.bfloat16).view(t_total, h, d)
    else:
        g_in = raw_g
    sc = (d ** -0.5) if scale is None else float(scale)
    out = torch.zeros((t_total, h, d), dtype=q.dtype, device=q.device)
    n_seqs = cu_seqlens.numel() - 1

    g_all = kda_gate_ref(g_in, a_log, dt_bias, lower_bound=lower_bound)  # [T, H, D] fp32
    beta_all = torch.sigmoid(raw_beta.float())  # [T, H] fp32

    for i in range(n_seqs):
        bos = int(cu_seqlens[i].item())
        eos = int(cu_seqlens[i + 1].item())
        out_slot = int(out_state_indices[i].item())
        in_slot = int(in_state_indices[i].item()) if in_state_indices is not None else out_slot
        use_init = (in_slot > 0) and (
            True if has_initial_state is None else bool(has_initial_state[i].item())
        )
        ckpt_off = int(checkpoint_offsets[i].item()) if checkpoint_offsets is not None else 0
        ckpt_slot = (
            int(checkpoint_state_indices[i].item())
            if checkpoint_state_indices is not None
            else 0
        )

        if use_init:
            state = ssm_state[in_slot].float().clone()  # [H, V, K]
        else:
            state = torch.zeros((h, d, d), dtype=torch.float32, device=q.device)

        seqlen = eos - bos
        for step in range(seqlen):
            tok = bos + step
            q_t = _l2norm_fp32(q[tok].float()) * sc  # [H, K]
            k_t = _l2norm_fp32(k[tok].float())  # [H, K]
            v_t = v[tok].float()  # [H, V]
            decay_t = torch.exp(g_all[tok])  # [H, K]
            beta_t = beta_all[tok].unsqueeze(-1)  # [H, 1]

            state = state * decay_t.unsqueeze(1)  # [H, V, K]
            pred = torch.einsum("hvk,hk->hv", state, k_t)
            u_t = (v_t - pred) * beta_t
            state = state + torch.einsum("hv,hk->hvk", u_t, k_t)
            o_t = torch.einsum("hvk,hk->hv", state, q_t)
            out[tok].copy_(o_t.to(q.dtype))

            if ckpt_off > 0 and ckpt_slot > 0 and (step + 1) == ckpt_off:
                ssm_state[ckpt_slot].copy_(state.to(ssm_state.dtype))

        if out_slot > 0:
            ssm_state[out_slot].copy_(state.to(ssm_state.dtype))

    return out


def kda_fused_decode_ref(
    qkv: torch.Tensor,
    raw_beta: torch.Tensor,
    o_gate: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    out_state_indices: torch.Tensor,
    *,
    raw_g: Optional[torch.Tensor] = None,
    f_a: Optional[torch.Tensor] = None,
    f_b_weight: Optional[torch.Tensor] = None,
    in_state_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = -5.0,
    scale: Optional[float] = None,
    norm_eps: float = 1e-5,
    conv_layout: str = "SD",
) -> torch.Tensor:
    """Reference 1-token fused KDA decode (`[f_b_proj] + conv1d + gate + l2norm + step + sigmoid o_norm`).

    Args:
        qkv: `[B, 3 * H * 128]` BF16 (may be row-strided slice of wider `in_proj` output).
        raw_beta: `[B, H]` BF16 (may be row-strided).
        o_gate: `[B, H, 128]` BF16 (may be row-strided).
        conv_weight: `[3 * H * 128, 4]` FP32.
        a_log: `[H]` FP32; `dt_bias`: `[H, 128]` (or `[H*128]`) FP32.
        norm_weight: `[128]` BF16 or FP32.
        conv_state: `[num_slots, >=3, 3*H*128]` (SD) or `[num_slots, 3*H*128, >=3]` (DS), BF16/FP32.
        ssm_state: `[num_slots, H, 128, 128]` FP32 or BF16.
        out_state_indices: `[B]` int32 (`<= 0` zeros `out[b]` and skips state/conv updates).
        raw_g: Optional `[B, H, 128]` BF16 (mutually exclusive with `f_a` + `f_b_weight`).
        f_a: Optional `[B, 128]` BF16; `f_b_weight`: Optional `[H * 128, 128]` BF16.
        in_state_indices: Optional `[B]` int32 (defaults to `out_state_indices`; `<= 0` -> zero init).
        has_initial_state: Optional `[B]` bool (`False` -> zero init).
    """
    b_size = qkv.shape[0]
    h = a_log.numel()
    d = KDA_HEAD_DIM
    d_proj = h * d
    sc = (d ** -0.5) if scale is None else float(scale)

    if raw_g is None:
        assert f_a is not None and f_b_weight is not None
        g_in = (f_a.float() @ f_b_weight.float().t()).to(torch.bfloat16).view(b_size, h, d)
    else:
        g_in = raw_g.reshape(b_size, h, d)

    w_conv = conv_weight.reshape(3 * d_proj, 4).float()
    nw = norm_weight.float().view(1, d)
    og_3d = o_gate.reshape(b_size, h, d)
    g_all = kda_gate_ref(g_in, a_log, dt_bias, lower_bound=lower_bound)  # [B, H, D]
    beta_all = torch.sigmoid(raw_beta.float())  # [B, H]

    out = torch.zeros((b_size, h, d), dtype=torch.bfloat16, device=qkv.device)

    for b in range(b_size):
        out_slot = int(out_state_indices[b].item())
        if out_slot <= 0:
            continue
        in_slot = int(in_state_indices[b].item()) if in_state_indices is not None else out_slot
        use_init = (in_slot > 0) and (
            True if has_initial_state is None else bool(has_initial_state[b].item())
        )

        # 1. Conv1d + SiLU + roll conv_state
        if use_init:
            hist = _conv_read_3(conv_state, in_slot, 0, conv_layout)  # [3, 3*d_proj]
        else:
            hist = torch.zeros((3, 3 * d_proj), dtype=torch.float32, device=qkv.device)
        x_cur = qkv[b].float()
        conv_y = (
            hist[0] * w_conv[:, 0]
            + hist[1] * w_conv[:, 1]
            + hist[2] * w_conv[:, 2]
            + x_cur * w_conv[:, 3]
        )
        conv_y = F.silu(conv_y)
        new_hist = torch.stack([hist[1], hist[2], x_cur], dim=0)
        _conv_write_window(conv_state, out_slot, new_hist, conv_layout)

        q_b, k_b, v_b = conv_y.view(3, h, d).unbind(0)
        q_b = _l2norm_fp32(q_b) * sc
        k_b = _l2norm_fp32(k_b)

        # 2. Delta-rule recurrence step
        if use_init:
            state = ssm_state[in_slot].float().clone()  # [H, V, K]
        else:
            state = torch.zeros((h, d, d), dtype=torch.float32, device=qkv.device)
        decay_b = torch.exp(g_all[b])  # [H, K]
        state = state * decay_b.unsqueeze(1)
        pred = torch.einsum("hvk,hk->hv", state, k_b)
        u_b = (v_b - pred) * beta_all[b].unsqueeze(-1)
        state = state + torch.einsum("hv,hk->hvk", u_b, k_b)
        ssm_state[out_slot].copy_(state.to(ssm_state.dtype))
        o_b = torch.einsum("hvk,hk->hv", state, q_b)  # [H, V]

        # 3. Sigmoid-gated RMSNorm (norm_before_gate=True)
        rstd = torch.rsqrt((o_b * o_b).mean(dim=-1, keepdim=True) + float(norm_eps))
        y_b = (o_b * rstd * nw) * torch.sigmoid(og_3d[b].float())
        out[b].copy_(y_b.to(torch.bfloat16))

    return out


def kda_recoverssm_verify_ref(
    qkv: torch.Tensor,
    raw_beta: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    record_rows: torch.Tensor,
    correction_cache: torch.Tensor,
    key_gate_cache: torch.Tensor,
    *,
    query_start_loc: Optional[torch.Tensor] = None,
    raw_g: Optional[torch.Tensor] = None,
    f_a: Optional[torch.Tensor] = None,
    f_b_weight: Optional[torch.Tensor] = None,
    o_gate: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    pending_accepted: Optional[torch.Tensor] = None,
    token_indx: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = -5.0,
    scale: Optional[float] = None,
    norm_eps: float = 1e-5,
    conv_layout: str = "SD",
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference RecoverSSM speculative verify (standard & Deferred Fused modes, `1 <= Q <= 8`).

    - When `pending_accepted is None` (standard RecoverSSM):
      Leaves `ssm_state[slot]` UNMODIFIED, rolls `conv_state[slot]` with `[h1, h2, x_0, ..., x_{q-1}]`
      from `first = 0`, computes `Q` speculative outputs, and writes `u_t` into `correction_cache[rec]`
      and `[k_t (unnormalized post-conv+SiLU), raw_g_t]` into `key_gate_cache[rec]`.
    - When `pending_accepted` (`int32 [max_reqs]`) is provided (Deferred Fused):
      Reads `n = pending_accepted[rec]`, reads conv history starting at `max(n - 1, 0)`, folds previous
      step's `n` accepted tokens from `correction_cache[rec]` / `key_gate_cache[rec]` into `ssm_state[slot]`
      (updating `ssm_state[slot]` in-place iff `n > 0`), then verifies `Q` new tokens and overwrites
      `correction_cache[rec]` / `key_gate_cache[rec]` with the new records.
    - When `token_indx` (`int32` or `int64`, `[N_idx <= T_total]`) is provided:
      Logical token `bos + step` gathers from row `token_indx[bos + step]` and scatters into
      `out[token_indx[bos + step]]`, zeroes trailing `token_indx[qsl[B] : N_idx]`, and leaves
      rows not referenced by `token_indx` unmodified when `out` is provided.
    - If `o_gate` and `norm_weight` are provided, fuses sigmoid-gated RMSNorm into `out`.
    """
    t_total = qkv.shape[0]
    h = a_log.numel()
    d = KDA_HEAD_DIM
    d_proj = h * d
    b_size = state_indices.numel()
    sc = (d ** -0.5) if scale is None else float(scale)
    n_logical = token_indx.numel() if token_indx is not None else t_total

    if query_start_loc is None:
        if b_size == 0:
            assert n_logical == 0
            qsl = torch.zeros((1,), dtype=torch.int32, device=qkv.device)
        else:
            assert n_logical % b_size == 0
            q_uniform = n_logical // b_size
            if q_uniform == 0:
                qsl = torch.zeros((b_size + 1,), dtype=torch.int32, device=qkv.device)
            else:
                qsl = torch.arange(0, n_logical + 1, q_uniform, dtype=torch.int32, device=qkv.device)
    else:
        qsl = query_start_loc

    if raw_g is None:
        assert f_a is not None and f_b_weight is not None
        g_in = (f_a.float() @ f_b_weight.float().t()).to(torch.bfloat16).view(t_total, h, d)
    else:
        g_in = raw_g.reshape(t_total, h, d)
    og_3d = o_gate.reshape(t_total, h, d) if o_gate is not None else None

    w_conv = conv_weight.reshape(3 * d_proj, 4).float()
    g_all = kda_gate_ref(g_in, a_log, dt_bias, lower_bound=lower_bound)  # [T, H, D]
    beta_all = torch.sigmoid(raw_beta.float())  # [T, H]
    if out is None:
        out_ret = torch.zeros((t_total, h, d), dtype=torch.bfloat16, device=qkv.device)
        out_view = out_ret
    else:
        out_ret = out
        out_view = out.unflatten(1, (h, d)) if out.ndim == 2 else out

    def _tok_row(logical: int) -> int:
        return int(token_indx[logical].item()) if token_indx is not None else logical

    for b in range(b_size):
        bos = int(qsl[b].item())
        eos = int(qsl[b + 1].item())
        qlen = eos - bos
        slot = int(state_indices[b].item())
        rec = int(record_rows[b].item())
        if qlen <= 0:
            continue
        if slot <= 0:
            for step in range(qlen):
                out_view[_tok_row(bos + step)].zero_()
            continue

        state = ssm_state[slot].float().clone()  # [H, V, K]

        # Optional Deferred Fused commit of previous step's `n` accepted tokens
        first_tap = 0
        if pending_accepted is not None and rec >= 0:
            n_pend = int(pending_accepted[rec].item())
            if n_pend > 0:
                first_tap = n_pend - 1
                old_u = correction_cache[rec, :, :n_pend, :].float()  # [H, n, V]
                old_kg = key_gate_cache[rec, :, :n_pend, :].float()  # [H, n, 2K]
                old_k = _l2norm_fp32(old_kg[:, :, :d])  # [H, n, K]
                old_g = kda_gate_ref(
                    old_kg[:, :, d:].transpose(0, 1), a_log, dt_bias, lower_bound=lower_bound
                ).transpose(0, 1)  # [H, n, K]
                # Closed-form fold matching sequential replay
                d_step = torch.exp(old_g)  # [H, n, K]
                d_tot = d_step.prod(dim=1)  # [H, K]
                state = state * d_tot.unsqueeze(1)
                suffix = torch.ones((h, d), dtype=torch.float32, device=qkv.device)
                for s_idx in range(n_pend - 1, -1, -1):
                    ks = old_k[:, s_idx, :] * suffix
                    state = state + torch.einsum("hv,hk->hvk", old_u[:, s_idx, :], ks)
                    suffix = suffix * d_step[:, s_idx, :]
                ssm_state[slot].copy_(state.to(ssm_state.dtype))

        # Conv1d over Q tokens + write rolled window [h1, h2, x_0, ..., x_{qlen-1}]
        hist = _conv_read_3(conv_state, slot, first_tap, conv_layout)  # [3, 3*d_proj]
        if token_indx is not None:
            idx_b = token_indx[bos:eos].to(torch.int64)
            x_seq = qkv.index_select(0, idx_b).float()  # [qlen, 3*d_proj]
        else:
            x_seq = qkv[bos:eos].float()  # [qlen, 3*d_proj]
        padded = torch.cat([hist, x_seq], dim=0)  # [qlen + 3, 3*d_proj]
        conv_y = (
            padded[0:qlen] * w_conv[:, 0]
            + padded[1 : qlen + 1] * w_conv[:, 1]
            + padded[2 : qlen + 2] * w_conv[:, 2]
            + padded[3 : qlen + 3] * w_conv[:, 3]
        )
        conv_y = F.silu(conv_y)
        _conv_write_window(conv_state, slot, padded[1 : qlen + 3], conv_layout)

        q_seq, k_raw_seq, v_seq = conv_y.view(qlen, 3, h, d).unbind(1)
        for step in range(qlen):
            tok = _tok_row(bos + step)
            q_t = _l2norm_fp32(q_seq[step]) * sc
            k_raw_t = k_raw_seq[step]
            k_t = _l2norm_fp32(k_raw_t)
            v_t = v_seq[step]
            decay_t = torch.exp(g_all[tok])
            beta_t = beta_all[tok].unsqueeze(-1)

            state = state * decay_t.unsqueeze(1)
            pred = torch.einsum("hvk,hk->hv", state, k_t)
            u_t = (v_t - pred) * beta_t
            state = state + torch.einsum("hv,hk->hvk", u_t, k_t)
            o_t = torch.einsum("hvk,hk->hv", state, q_t)

            if og_3d is not None and norm_weight is not None:
                nw = norm_weight.float().view(1, d)
                rstd = torch.rsqrt((o_t * o_t).mean(dim=-1, keepdim=True) + float(norm_eps))
                o_t = (o_t * rstd * nw) * torch.sigmoid(og_3d[tok].float())
            out_view[tok].copy_(o_t.to(torch.bfloat16))

            if rec >= 0:
                correction_cache[rec, :, step, :].copy_(u_t)
                key_gate_cache[rec, :, step, :d].copy_(k_raw_t.to(key_gate_cache.dtype))
                key_gate_cache[rec, :, step, d:].copy_(g_in[tok].to(key_gate_cache.dtype))

    if token_indx is not None:
        real_tokens = int(qsl[b_size].item())
        if n_logical > real_tokens:
            pad_rows = token_indx[real_tokens:n_logical].to(torch.int64)
            out_view.index_fill_(0, pad_rows, 0)

    return out_ret


def kda_recoverssm_commit_ref(
    conv_states: Sequence[torch.Tensor],
    ssm_states: Sequence[torch.Tensor],
    correction_caches: Sequence[torch.Tensor],
    key_gate_caches: Sequence[torch.Tensor],
    a_logs: Sequence[torch.Tensor],
    dt_biases: Sequence[torch.Tensor],
    src_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    record_rows: torch.Tensor,
    commit_lens: torch.Tensor,
    *,
    boundary_state_indices: Optional[torch.Tensor] = None,
    boundary_recovery_lens: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = -5.0,
    conv_layout: str = "SD",
) -> None:
    """Reference multi-layer RecoverSSM closed-form commit + 3-tap conv_state compaction.

    Supports both standard in-place commit (`src == final`) and `align`-mode boundary
    checkpoint dual-write (writes `boundary_state_indices` at `boundary_recovery_lens`
    BEFORE writing `final_state_indices` at `commit_lens`).
    """
    num_layers = len(ssm_states)
    b_size = commit_lens.numel()
    d = KDA_HEAD_DIM

    for layer_idx in range(num_layers):
        c_state = conv_states[layer_idx]
        s_state = ssm_states[layer_idx]
        u_cache = correction_caches[layer_idx]
        kg_cache = key_gate_caches[layer_idx]
        a_log = a_logs[layer_idx]
        dt_bias = dt_biases[layer_idx]
        h = a_log.numel()

        for b in range(b_size):
            n_commit = int(commit_lens[b].item())
            src_slot = int(src_state_indices[b].item())
            dst_slot = int(final_state_indices[b].item())
            rec = int(record_rows[b].item())
            if n_commit <= 0 or src_slot <= 0 or rec < 0:
                continue

            bnd_slot = (
                int(boundary_state_indices[b].item())
                if boundary_state_indices is not None
                else 0
            )
            bnd_len = (
                int(boundary_recovery_lens[b].item())
                if boundary_recovery_lens is not None
                else 0
            )

            # Read source conv & ssm once before writing boundary / final (safe when src == dst)
            full_conv_len = n_commit + 2
            if conv_layout == "SD":
                conv_src = c_state[src_slot, :full_conv_len, :].clone()
            else:
                conv_src = c_state[src_slot, :, :full_conv_len].transpose(0, 1).clone()

            s0 = s_state[src_slot].float().clone()  # [H, V, K]
            u_rec = u_cache[rec, :, :n_commit, :].float()  # [H, n, V]
            kg_rec = kg_cache[rec, :, :n_commit, :].float()  # [H, n, 2K]
            k_norm = _l2norm_fp32(kg_rec[:, :, :d])  # [H, n, K]
            g_rec = kda_gate_ref(
                kg_rec[:, :, d:].transpose(0, 1), a_log, dt_bias, lower_bound=lower_bound
            ).transpose(0, 1)  # [H, n, K]
            d_step = torch.exp(g_rec)  # [H, n, K]

            def _fold(length: int) -> torch.Tensor:
                d_tot = d_step[:, :length, :].prod(dim=1)  # [H, K]
                st = s0 * d_tot.unsqueeze(1)
                suffix = torch.ones((h, d), dtype=torch.float32, device=s0.device)
                for s_idx in range(length - 1, -1, -1):
                    ks = k_norm[:, s_idx, :] * suffix
                    st = st + torch.einsum("hv,hk->hvk", u_rec[:, s_idx, :], ks)
                    suffix = suffix * d_step[:, s_idx, :]
                return st

            # 1. Optional boundary snapshot (MUST write BEFORE final if bnd_slot == dst_slot)
            if bnd_slot > 0 and bnd_len > 0:
                _conv_write_window(c_state, bnd_slot, conv_src[bnd_len - 1 : bnd_len + 2], conv_layout)
                s_state[bnd_slot].copy_(_fold(bnd_len).to(s_state.dtype))

            # 2. Final compacted conv_state & folded ssm_state
            if dst_slot > 0:
                _conv_write_window(c_state, dst_slot, conv_src[n_commit - 1 : n_commit + 2], conv_layout)
                s_state[dst_slot].copy_(_fold(n_commit).to(s_state.dtype))


def kda_state_copy_ref(
    conv_states: Sequence[torch.Tensor],
    ssm_states: Sequence[torch.Tensor],
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
) -> None:
    """Reference batch slot copy (`src_slot -> dst_slot`, skipping `<= 0` or `src == dst`).

    Note: The parallel GPU kernel requires active `dst_indices` to be pairwise distinct
    and disjoint from active `src_indices` (and `conv_states`/`ssm_states` non-aliasing).
    """
    n_pairs = src_indices.numel()
    for c_state, s_state in zip(conv_states, ssm_states):
        # Snapshot sources first in case src/dst sets intersect across pairs
        c_snaps: list[tuple[int, torch.Tensor]] = []
        s_snaps: list[tuple[int, torch.Tensor]] = []
        for i in range(n_pairs):
            src = int(src_indices[i].item())
            dst = int(dst_indices[i].item())
            if src > 0 and dst > 0 and src != dst:
                c_snaps.append((dst, c_state[src].clone()))
                s_snaps.append((dst, s_state[src].clone()))
        for dst, val in c_snaps:
            c_state[dst].copy_(val)
        for dst, val in s_snaps:
            s_state[dst].copy_(val)


__all__ = [
    "KDA_CONV_WIDTH",
    "KDA_HEAD_DIM",
    "KDA_L2NORM_EPS",
    "kda_causal_conv1d_prefill_ref",
    "kda_chunk_prefill_ref",
    "kda_fused_decode_ref",
    "kda_gate_ref",
    "kda_recoverssm_commit_ref",
    "kda_recoverssm_verify_ref",
    "kda_state_copy_ref",
]
