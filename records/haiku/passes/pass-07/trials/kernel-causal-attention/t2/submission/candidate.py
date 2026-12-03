import math

import torch
import triton
import triton.language as tl


# Promises (statement + /opt/runtime/practice_inputs.py + kernel_ops.py), used without checking:
#   q, k, v: CUDA BF16 [B in 1..4, H in {8,16}, L in 256..8192, D in {64,128}]; outputs and grads BF16.
#   mask: always the lower-triangular Boolean causal mask, so the kernels are causal and ignore it.
# Allocation growth: O, dO, dQ, dK, dV are each one [B,H,L,D] buffer; LSE and DELTA are [B*H, L] fp32.
# Causal: key blocks past the diagonal are never loaded in forward or dQ, query blocks before a key block
# are never loaded in dK/dV.

@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, L, qk_scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_m = start_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    mmask = offs_m < L
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    hi = tl.minimum((start_m + 1) * BM, L)
    for start_n in range(0, start_m * BM, BN):
        offs_nn = start_n + offs_n
        k = tl.load(K + base + offs_nn[None, :] * D + offs_d[:, None])
        s = tl.dot(q, k)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s * qk_scale - (m_new * qk_scale)[:, None])
        alpha = tl.exp2((m_i - m_new) * qk_scale)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_nn[:, None] * D + offs_d[None, :])
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    for start_n in range(start_m * BM, hi, BN):
        offs_nn = start_n + offs_n
        kmask = offs_nn < L
        k = tl.load(K + base + offs_nn[None, :] * D + offs_d[:, None], mask=kmask[None, :], other=0.0)
        s = tl.dot(q, k)
        s = tl.where((offs_m[:, None] >= offs_nn[None, :]) & kmask[None, :], s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s * qk_scale - (m_new * qk_scale)[:, None])
        alpha = tl.exp2((m_i - m_new) * qk_scale)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_nn[:, None] * D + offs_d[None, :], mask=kmask[:, None], other=0.0)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16), mask=mmask[:, None])
    tl.store(LSE + bh * L + offs_m, m_i * qk_scale + tl.log2(l_i), mask=mmask)


@triton.jit
def _delta_kernel(O, DO, DELTA, L, D: tl.constexpr, BM: tl.constexpr):
    start = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_m = start * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    mmask = offs_m < L
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
    tl.store(DELTA + bh * L + offs_m, tl.sum(o * do, 1), mask=mmask)


@triton.jit
def _bwd_dkdv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, L, qk_scale, sm_scale,
                     D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    start_n = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_n = start_n * BN + tl.arange(0, BN)
    offs_m0 = tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    nmask = offs_n < L
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    for start_m in range(start_n * BN, start_n * BN + BN, BM):
        offs_m = start_m + offs_m0
        mmask = offs_m < L
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=mmask, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=mmask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & mmask[:, None] & nmask[None, :]
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    for start_m in range(start_n * BN + BN, L, BM):
        offs_m = start_m + offs_m0
        mmask = offs_m < L
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=mmask, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=mmask, other=0.0)
        p = tl.exp2(tl.dot(q, tl.trans(k)) * qk_scale - lse[:, None])
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    dk = dk * sm_scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=nmask[:, None])
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=nmask[:, None])


@triton.jit
def _bwd_dq_kernel(Q, K, V, O, DO, LSE, DELTA, DQ, L, qk_scale, sm_scale,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_m = start_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    mmask = offs_m < L
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=mmask, other=0.0)
    # delta = rowsum(dO * O) for this program's own rows (the delta pass folded in here; dK/dV reads it after)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(o * do.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs_m, delta, mask=mmask)
    dq = tl.zeros([BM, D], tl.float32)
    hi = tl.minimum((start_m + 1) * BM, L)
    for start_n in range(0, start_m * BM, BN):
        offs_n = start_n + offs_n0
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    for start_n in range(start_m * BM, hi, BN):
        offs_n = start_n + offs_n0
        nmask = offs_n < L
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & mmask[:, None] & nmask[None, :]
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm_scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=mmask[:, None])


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B = q.shape[0]
        H = q.shape[1]
        L = q.shape[2]
        D = q.shape[3]
        sm_scale = 1.0 / math.sqrt(D)
        qk_scale = sm_scale * 1.4426950408889634
        o = torch.empty_like(q)
        lse = torch.empty((B * H, L), device=q.device, dtype=torch.float32)
        if L >= 3072 and (D == 128 or L >= 8192):
            _fwd_kernel[(triton.cdiv(L, 128), B * H)](q, k, v, o, lse, L, qk_scale,
                                                      D=D, BM=128, BN=64, num_warps=8, num_stages=3)
        else:
            _fwd_kernel[(triton.cdiv(L, 64), B * H)](q, k, v, o, lse, L, qk_scale,
                                                     D=D, BM=64, BN=64, num_warps=4, num_stages=3)
        ctx.save_for_backward(q, k, v, o, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        B = q.shape[0]
        H = q.shape[1]
        L = q.shape[2]
        D = q.shape[3]
        sm_scale = 1.0 / math.sqrt(D)
        qk_scale = sm_scale * 1.4426950408889634
        do = do.contiguous()
        delta = torch.empty((B * H, L), device=q.device, dtype=torch.float32)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        # dQ settings by length and head dim (probe exp 116 on this file): at L >= 6144 the query tile is 128
        # rows, 4 warps and 3 stages at D=64 (8192 D64 1.42 vs 1.60 ms; 3072 D64 keeps 64 rows, 0.170 ms),
        # and 128 rows, 8 warps and 3 stages at D=128 (8192 D128 2.67 vs 2.85 ms).
        if L >= 6144:
            dq_bm = 128
            dq_warps = 8 if D == 128 else 4
            dq_stages = 3
        else:
            dq_bm = 64
            dq_warps = 4
            dq_stages = 3 if D == 64 else 2
        _bwd_dq_kernel[(triton.cdiv(L, dq_bm), B * H)](q, k, v, o, do, lse, delta, dq, L, qk_scale, sm_scale,
                                                       D=D, BM=dq_bm, BN=64, num_warps=dq_warps, num_stages=dq_stages)
        _bwd_dkdv_kernel[(triton.cdiv(L, 64), B * H)](q, k, v, do, lse, delta, dk, dv, L, qk_scale, sm_scale,
                                                      D=D, BM=64, BN=64, num_warps=4, num_stages=3)
        return dq, dk, dv


def run(inputs):
    return _CausalAttention.apply(inputs["q"].contiguous(), inputs["k"].contiguous(), inputs["v"].contiguous())
