import math

import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd(Q, K, V, O, LSE, L, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    start_m = tl.num_programs(0) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_m = start_m * BM + tl.arange(0, BM)
    offs_d = tl.max_contiguous(tl.arange(0, D), D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    m_i = tl.full([BM], -1.0e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    hi = (start_m + 1) * BM
    full_hi = (start_m * BM) // BN * BN
    k_ptr = tl.make_block_ptr(base=K + base, shape=(L, D), strides=(D, 1), offsets=(0, 0), block_shape=(BN, D), order=(1, 0))
    v_ptr = tl.make_block_ptr(base=V + base, shape=(L, D), strides=(D, 1), offsets=(0, 0), block_shape=(BN, D), order=(1, 0))
    for start_n in range(0, full_hi, BN):
        k = tl.load(k_ptr)
        s = tl.dot(q, tl.trans(k)) * scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptr)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        k_ptr = tl.advance(k_ptr, (BN, 0))
        v_ptr = tl.advance(v_ptr, (BN, 0))
    for start_n in range(full_hi, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L)
        s = tl.where(valid, s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=offs_m[:, None] < L)
    tl.store(LSE + bh * L + offs_m, m_i + tl.log2(l_i), mask=offs_m < L)


@triton.jit
def _attn_delta(DO, O, DELTA, R, D: tl.constexpr, BR: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, D)
    ptrs = rows[:, None] * D + cols[None, :]
    mask = rows[:, None] < R
    do = tl.load(DO + ptrs, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(O + ptrs, mask=mask, other=0.0).to(tl.float32)
    tl.store(DELTA + rows, tl.sum(do * o, 1), mask=rows < R)


@triton.jit
def _attn_bwd_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV, L, scale, sm, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    start_n = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_n = start_n * BN + tl.arange(0, BN)
    offs_d = tl.max_contiguous(tl.arange(0, D), D)
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    qlo = (start_n * BN) // BM * BM
    qfull = (start_n * BN + BN + BM - 1) // BM * BM
    tl.assume(qfull >= qlo)
    tl.assume(qlo >= 0)
    for start_m in range(qlo, qfull, BM):
        offs_m = start_m + tl.arange(0, BM)
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < L) & (offs_n[None, :] < L)
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    for start_m in range(qfull, L, BM):
        offs_m = start_m + tl.arange(0, BM)
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    dk = dk * sm
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=offs_n[:, None] < L)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=offs_n[:, None] < L)


@triton.jit
def _attn_bwd_dq(Q, K, V, DO, O, LSE, DELTA, DQ, L, scale, sm, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    start_m = tl.num_programs(0) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_m = start_m * BM + tl.arange(0, BM)
    offs_d = tl.max_contiguous(tl.arange(0, D), D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs_m, delta, mask=offs_m < L)
    dq = tl.zeros([BM, D], tl.float32)
    hi = (start_m + 1) * BM
    full_hi = (start_m * BM) // BN * BN
    k_ptr = tl.make_block_ptr(base=K + base, shape=(L, D), strides=(D, 1), offsets=(0, 0), block_shape=(BN, D), order=(1, 0))
    v_ptr = tl.make_block_ptr(base=V + base, shape=(L, D), strides=(D, 1), offsets=(0, 0), block_shape=(BN, D), order=(1, 0))
    for start_n in range(0, full_hi, BN):
        k = tl.load(k_ptr)
        v = tl.load(v_ptr)
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
        k_ptr = tl.advance(k_ptr, (BN, 0))
        v_ptr = tl.advance(v_ptr, (BN, 0))
    for start_n in range(full_hi, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < L) & (offs_n[None, :] < L)
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=offs_m[:, None] < L)


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B, H, L, D = q.shape
        BH = B * H
        sm = 1.0 / math.sqrt(D)
        scale = sm * 1.4426950408889634
        o = torch.empty_like(q)
        lse = torch.empty((BH, L), dtype=torch.float32, device=q.device)
        BM = 64
        BN = 64
        nw = 4
        grid = (triton.cdiv(L, BM), BH)
        _attn_fwd[grid](q, k, v, o, lse, L, scale, D=D, BM=BM, BN=BN, num_warps=nw)
        ctx.save_for_backward(q, k, v, o, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        B, H, L, D = q.shape
        BH = B * H
        sm = 1.0 / math.sqrt(D)
        scale = sm * 1.4426950408889634
        do = do.contiguous()
        delta = torch.empty((BH, L), dtype=torch.float32, device=q.device)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dq = torch.empty_like(q)
        dkBM = 128
        dkBN = 64
        dkNW = 4
        dkNS = 2
        dqBM = 64
        dqBN = 64
        dqNW = 4
        dqNS = 3
        if D == 128:
            dkBM = 64
            dkBN = 64
            dkNW = 4
            dkNS = 2
            dqBM = 128
            dqBN = 64
            dqNW = 8
            dqNS = 4
        _attn_bwd_dq[(triton.cdiv(L, dqBM), BH)](q, k, v, do, o, lse, delta, dq, L, scale, sm, D=D, BM=dqBM, BN=dqBN, num_warps=dqNW, num_stages=dqNS)
        _attn_bwd_dkdv[(triton.cdiv(L, dkBN), BH)](q, k, v, do, lse, delta, dk, dv, L, scale, sm, D=D, BM=dkBM, BN=dkBN, num_warps=dkNW, num_stages=dkNS)
        return dq, dk, dv


def run(inputs):
    q = inputs["q"].contiguous()
    k = inputs["k"].contiguous()
    v = inputs["v"].contiguous()
    return _CausalAttention.apply(q, k, v)
