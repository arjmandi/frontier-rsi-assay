import math

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
NEG = tl.constexpr(-1.0e30)


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, N, scale2,
                BLOCK: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid = tl.num_programs(0) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * N * HEAD_DIM
    offs_m = pid * BLOCK + tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HEAD_DIM)
    r0 = pid * BLOCK
    q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
                mask=offs_m[:, None] < N, other=0.0)
    m_i = tl.full([BLOCK], NEG, tl.float32)
    l_i = tl.zeros([BLOCK], tl.float32)
    acc = tl.zeros([BLOCK, HEAD_DIM], tl.float32)
    # Fully visible key blocks: no causal or tail masking needed.
    for start_n in range(0, r0, BLOCK):
        k = tl.load(K + base + (start_n + offs_n)[:, None] * HEAD_DIM + offs_d[None, :])
        v = tl.load(V + base + (start_n + offs_n)[:, None] * HEAD_DIM + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * scale2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    # Diagonal block: causal and tail masks.
    for start_n in range(r0, tl.minimum(r0 + BLOCK, N), BLOCK):
        cols = start_n + offs_n
        kv_mask = cols[:, None] < N
        k = tl.load(K + base + cols[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + cols[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale2
        valid = (cols[None, :] <= offs_m[:, None]) & (cols[None, :] < N)
        s = tl.where(valid, s, NEG)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], acc.to(tl.bfloat16),
             mask=offs_m[:, None] < N)
    tl.store(LSE + bh * N + offs_m, lse, mask=offs_m < N)


@triton.jit
def _delta_kernel(O, DO, DELTA, N, BLOCK: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HEAD_DIM)
    ptr = bh * N * HEAD_DIM + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
    mask = offs_m[:, None] < N
    o = tl.load(O + ptr, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(DO + ptr, mask=mask, other=0.0).to(tl.float32)
    tl.store(DELTA + bh * N + offs_m, tl.sum(o * do, 1), mask=offs_m < N)


@triton.jit
def _dkdv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, N, scale2, scale,
                 BLOCK: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid = tl.num_programs(0) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * N * HEAD_DIM
    c0 = pid * BLOCK
    offs_n = c0 + tl.arange(0, BLOCK)
    offs_m = tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HEAD_DIM)
    kv_mask = offs_n[:, None] < N
    k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
    dk = tl.zeros([BLOCK, HEAD_DIM], tl.float32)
    dv = tl.zeros([BLOCK, HEAD_DIM], tl.float32)
    # Diagonal query block: causal and tail masks.
    for m0 in range(c0, tl.minimum(c0 + BLOCK, N), BLOCK):
        rows = m0 + offs_m
        row_mask = rows[:, None] < N
        q = tl.load(Q + base + rows[:, None] * HEAD_DIM + offs_d[None, :], mask=row_mask, other=0.0)
        do = tl.load(DO + base + rows[:, None] * HEAD_DIM + offs_d[None, :], mask=row_mask, other=0.0)
        lse = tl.load(LSE + bh * N + rows, mask=rows < N, other=0.0)
        delta = tl.load(DELTA + bh * N + rows, mask=rows < N, other=0.0)
        st = tl.dot(k, tl.trans(q)) * scale2
        valid = (offs_n[:, None] <= rows[None, :]) & (offs_n[:, None] < N) & (rows[None, :] < N)
        pt = tl.exp2(tl.where(valid, st, NEG) - lse[None, :])
        dv += tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - delta[None, :])
        dk += tl.dot(dst.to(tl.bfloat16), q)
    # Later query blocks are fully visible; only the tail needs masking.
    for m0 in range(c0 + BLOCK, N, BLOCK):
        rows = m0 + offs_m
        row_mask = rows[:, None] < N
        q = tl.load(Q + base + rows[:, None] * HEAD_DIM + offs_d[None, :], mask=row_mask, other=0.0)
        do = tl.load(DO + base + rows[:, None] * HEAD_DIM + offs_d[None, :], mask=row_mask, other=0.0)
        lse = tl.load(LSE + bh * N + rows, mask=rows < N, other=0.0)
        delta = tl.load(DELTA + bh * N + rows, mask=rows < N, other=0.0)
        st = tl.dot(k, tl.trans(q)) * scale2
        pt = tl.exp2(st - lse[None, :])
        dv += tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - delta[None, :])
        dk += tl.dot(dst.to(tl.bfloat16), q)
    tl.store(DK + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], (dk * scale).to(tl.bfloat16), mask=kv_mask)
    tl.store(DV + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], dv.to(tl.bfloat16), mask=kv_mask)


@triton.jit
def _dq_kernel(Q, K, V, DO, LSE, DELTA, DQ, N, scale2, scale,
               BLOCK: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid = tl.num_programs(0) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * N * HEAD_DIM
    r0 = pid * BLOCK
    offs_m = r0 + tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HEAD_DIM)
    row_mask = offs_m[:, None] < N
    q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=row_mask, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=row_mask, other=0.0)
    lse = tl.load(LSE + bh * N + offs_m, mask=offs_m < N, other=0.0)
    delta = tl.load(DELTA + bh * N + offs_m, mask=offs_m < N, other=0.0)
    dq = tl.zeros([BLOCK, HEAD_DIM], tl.float32)
    for start_n in range(0, r0, BLOCK):
        k = tl.load(K + base + (start_n + offs_n)[:, None] * HEAD_DIM + offs_d[None, :])
        v = tl.load(V + base + (start_n + offs_n)[:, None] * HEAD_DIM + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * scale2
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    for start_n in range(r0, tl.minimum(r0 + BLOCK, N), BLOCK):
        cols = start_n + offs_n
        kv_mask = cols[:, None] < N
        k = tl.load(K + base + cols[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + cols[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale2
        valid = (cols[None, :] <= offs_m[:, None]) & (cols[None, :] < N)
        p = tl.exp2(tl.where(valid, s, NEG) - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQ + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], (dq * scale).to(tl.bfloat16),
             mask=row_mask)


BLOCK_FWD = 64
BLOCK_BWD = 64


def _fwd(q, k, v):
    B, H, N, D = q.shape
    o = torch.empty_like(q)
    lse = torch.empty((B * H, N), device=q.device, dtype=torch.float32)
    scale = 1.0 / math.sqrt(D)
    grid = (triton.cdiv(N, BLOCK_FWD), B * H)
    _fwd_kernel[grid](q, k, v, o, lse, N, scale * LOG2E,
                      BLOCK=BLOCK_FWD, HEAD_DIM=D, num_warps=4, num_stages=3)
    return o, lse


def _bwd(q, k, v, o, lse, do):
    B, H, N, D = q.shape
    do = do.contiguous()
    scale = 1.0 / math.sqrt(D)
    delta = torch.empty((B * H, N), device=q.device, dtype=torch.float32)
    _delta_kernel[(triton.cdiv(N, 128), B * H)](o, do, delta, N, BLOCK=128, HEAD_DIM=D, num_warps=4)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dq = torch.empty_like(q)
    grid = (triton.cdiv(N, BLOCK_BWD), B * H)
    _dkdv_kernel[grid](q, k, v, do, lse, delta, dk, dv, N, scale * LOG2E, scale,
                       BLOCK=BLOCK_BWD, HEAD_DIM=D, num_warps=4, num_stages=1)
    _dq_kernel[grid](q, k, v, do, lse, delta, dq, N, scale * LOG2E, scale,
                     BLOCK=BLOCK_BWD, HEAD_DIM=D, num_warps=4, num_stages=3 if D == 64 else 2)
    return dq, dk, dv


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        o, lse = _fwd(q, k, v)
        ctx.save_for_backward(q, k, v, o, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        return _bwd(q, k, v, o, lse, do)


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    q = inputs["q"].contiguous()
    k = inputs["k"].contiguous()
    v = inputs["v"].contiguous()
    return _CausalAttention.apply(q, k, v)
