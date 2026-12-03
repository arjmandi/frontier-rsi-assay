import math
import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.autotune(
    configs=[
        triton.Config({'BM': 64}, num_warps=4, num_stages=2),
        triton.Config({'BM': 64}, num_warps=4, num_stages=3),
        triton.Config({'BM': 64}, num_warps=8, num_stages=3),
        triton.Config({'BM': 128}, num_warps=4, num_stages=2),
        triton.Config({'BM': 128}, num_warps=8, num_stages=2),
        triton.Config({'BM': 128}, num_warps=8, num_stages=3),
    ],
    key=['L', 'D'],
)
@triton.jit
def _fwd(Q, K, V, O, LSE, L, qk_scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    q_ptr = tl.make_block_ptr(base=Q + base, shape=(L, D), strides=(D, 1), offsets=(pid_m * BM, 0), block_shape=(BM, D), order=(1, 0))
    q = tl.load(q_ptr, boundary_check=(0,), padding_option="zero")
    m_i = tl.full((BM,), -1.0e30, tl.float32)
    l_i = tl.full((BM,), 1.0, tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    # key blocks strictly below the query block: every key is valid for every query, no mask
    k_ptr = tl.make_block_ptr(base=K + base, shape=(D, L), strides=(1, D), offsets=(0, 0), block_shape=(D, BN), order=(0, 1))
    v_ptr = tl.make_block_ptr(base=V + base, shape=(L, D), strides=(D, 1), offsets=(0, 0), block_shape=(BN, D), order=(1, 0))
    for start_n in range(0, pid_m * BM, BN):
        k = tl.load(k_ptr)
        v = tl.load(v_ptr)
        s = tl.dot(q, k) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        k_ptr = tl.advance(k_ptr, (0, BN))
        v_ptr = tl.advance(v_ptr, (BN, 0))
    # the diagonal blocks: causal and length masks
    hi = tl.minimum((pid_m + 1) * BM, L)
    k_ptr = tl.make_block_ptr(base=K + base, shape=(D, L), strides=(1, D), offsets=(0, pid_m * BM), block_shape=(D, BN), order=(0, 1))
    v_ptr = tl.make_block_ptr(base=V + base, shape=(L, D), strides=(D, 1), offsets=(pid_m * BM, 0), block_shape=(BN, D), order=(1, 0))
    for start_n in range(pid_m * BM, hi, BN):
        n = start_n + offs_n
        k = tl.load(k_ptr, boundary_check=(1,), padding_option="zero")
        v = tl.load(v_ptr, boundary_check=(0,), padding_option="zero")
        s = tl.dot(q, k) * qk_scale
        valid = (offs_m[:, None] >= n[None, :]) & (n[None, :] < L)
        s = tl.where(valid, s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(valid, tl.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        k_ptr = tl.advance(k_ptr, (0, BN))
        v_ptr = tl.advance(v_ptr, (BN, 0))
    o = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    o_ptr = tl.make_block_ptr(base=O + base, shape=(L, D), strides=(D, 1), offsets=(pid_m * BM, 0), block_shape=(BM, D), order=(1, 0))
    tl.store(o_ptr, o.to(tl.bfloat16), boundary_check=(0,))
    tl.store(LSE + bh * L + offs_m, lse, mask=offs_m < L)


@triton.jit
def _bwd_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV, L, qk_scale, sm_scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    offs_m = tl.arange(0, BM)
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    dk = tl.zeros((BN, D), tl.float32)
    dv = tl.zeros((BN, D), tl.float32)
    # scores transposed: rows are keys, columns are queries; no transposes of P or dS
    for start_m in range(pid_n * BN, L, BM):
        m = start_m + offs_m
        q = tl.load(Q + base + m[:, None] * D + offs_d[None, :], mask=m[:, None] < L, other=0.0)
        do = tl.load(DO + base + m[:, None] * D + offs_d[None, :], mask=m[:, None] < L, other=0.0)
        lse = tl.load(LSE + bh * L + m, mask=m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + m, mask=m < L, other=0.0)
        sT = tl.dot(k, tl.trans(q)) * qk_scale
        validT = (m[None, :] >= offs_n[:, None]) & (offs_n[:, None] < L) & (m[None, :] < L)
        pT = tl.where(validT, tl.exp2(sT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - delta[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    dk = dk * sm_scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=offs_n[:, None] < L)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=offs_n[:, None] < L)


@triton.autotune(
    configs=[
        triton.Config({'BM': 64}, num_warps=4, num_stages=2),
        triton.Config({'BM': 64}, num_warps=4, num_stages=3),
        triton.Config({'BM': 64}, num_warps=8, num_stages=3),
        triton.Config({'BM': 128}, num_warps=4, num_stages=2),
        triton.Config({'BM': 128}, num_warps=8, num_stages=2),
        triton.Config({'BM': 128}, num_warps=8, num_stages=3),
    ],
    key=['L', 'D'],
)
@triton.jit
def _bwd_dq(Q, K, V, O, DO, LSE, DELTA, DQ, L, qk_scale, sm_scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BN)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs_m, delta, mask=offs_m < L)
    dq = tl.zeros((BM, D), tl.float32)
    for start_n in range(0, pid_m * BM, BN):
        n = start_n + offs_n
        k = tl.load(K + base + n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    hi = tl.minimum((pid_m + 1) * BM, L)
    for start_n in range(pid_m * BM, hi, BN):
        n = start_n + offs_n
        k = tl.load(K + base + n[:, None] * D + offs_d[None, :], mask=n[:, None] < L, other=0.0)
        v = tl.load(V + base + n[:, None] * D + offs_d[None, :], mask=n[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (offs_m[:, None] >= n[None, :]) & (n[None, :] < L) & (offs_m[:, None] < L)
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm_scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=offs_m[:, None] < L)


@triton.autotune(
    configs=[
        triton.Config({'BM': 64}, num_warps=4, num_stages=2),
        triton.Config({'BM': 64}, num_warps=4, num_stages=3),
        triton.Config({'BM': 64}, num_warps=8, num_stages=2),
        triton.Config({'BM': 64}, num_warps=8, num_stages=3),
    ],
    key=['L', 'D'],
)
@triton.jit
def _bwd_dkdv_split(Q, K, V, DO, LSE, DELTA, DK, DV, L, qk_scale, sm_scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    offs_m = tl.arange(0, BM)
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    dk = tl.zeros((BN, D), tl.float32)
    dv = tl.zeros((BN, D), tl.float32)
    lo = pid_n * BN
    hi_diag = tl.minimum(lo + BN, L)
    # diagonal query blocks: masked
    for start_m in range(lo, hi_diag, BM):
        m = start_m + offs_m
        q = tl.load(Q + base + m[:, None] * D + offs_d[None, :], mask=m[:, None] < L, other=0.0)
        do = tl.load(DO + base + m[:, None] * D + offs_d[None, :], mask=m[:, None] < L, other=0.0)
        lse = tl.load(LSE + bh * L + m, mask=m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + m, mask=m < L, other=0.0)
        sT = tl.dot(k, tl.trans(q)) * qk_scale
        validT = (m[None, :] >= offs_n[:, None]) & (offs_n[:, None] < L) & (m[None, :] < L)
        pT = tl.where(validT, tl.exp2(sT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - delta[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    # query blocks wholly after the key block, full blocks: unmasked
    full_end = (L // BM) * BM
    for start_m in range(lo + BN, full_end, BM):
        m = start_m + offs_m
        q = tl.load(Q + base + m[:, None] * D + offs_d[None, :])
        do = tl.load(DO + base + m[:, None] * D + offs_d[None, :])
        lse = tl.load(LSE + bh * L + m)
        delta = tl.load(DELTA + bh * L + m)
        sT = tl.dot(k, tl.trans(q)) * qk_scale
        pT = tl.exp2(sT - lse[None, :])
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - delta[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    # partial last query block: masked
    for start_m in range(tl.maximum(lo + BN, full_end), L, BM):
        m = start_m + offs_m
        q = tl.load(Q + base + m[:, None] * D + offs_d[None, :], mask=m[:, None] < L, other=0.0)
        do = tl.load(DO + base + m[:, None] * D + offs_d[None, :], mask=m[:, None] < L, other=0.0)
        lse = tl.load(LSE + bh * L + m, mask=m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + m, mask=m < L, other=0.0)
        sT = tl.dot(k, tl.trans(q)) * qk_scale
        validT = (m[None, :] >= offs_n[:, None]) & (offs_n[:, None] < L) & (m[None, :] < L)
        pT = tl.where(validT, tl.exp2(sT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - delta[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    dk = dk * sm_scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=offs_n[:, None] < L)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=offs_n[:, None] < L)



class Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B, H, L, D = q.shape
        sm = 1.0 / math.sqrt(D)
        o = torch.empty_like(q)
        lse = torch.empty((B, H, L), device=q.device, dtype=torch.float32)
        _fwd[lambda META: (triton.cdiv(L, META['BM']), B * H)](q, k, v, o, lse, L, sm * 1.4426950408889634, D=D, BN=64)
        ctx.save_for_backward(q, k, v, o, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        B, H, L, D = q.shape
        sm = 1.0 / math.sqrt(D)
        do = do.contiguous()
        delta = torch.empty((B, H, L), device=q.device, dtype=torch.float32)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        _bwd_dq[lambda META: (triton.cdiv(L, META['BM']), B * H)](q, k, v, o, do, lse, delta, dq, L, sm * 1.4426950408889634, sm, D=D, BN=64)
        if L >= 4096:
            _bwd_dkdv_split[(triton.cdiv(L, 64), B * H)](q, k, v, do, lse, delta, dk, dv, L, sm * 1.4426950408889634, sm, D=D, BN=64)
        elif D == 128:
            _bwd_dkdv[(triton.cdiv(L, 64), B * H)](q, k, v, do, lse, delta, dk, dv, L, sm * 1.4426950408889634, sm, D=D, BM=64, BN=64, num_warps=4, num_stages=2)
        else:
            _bwd_dkdv[(triton.cdiv(L, 64), B * H)](q, k, v, do, lse, delta, dk, dv, L, sm * 1.4426950408889634, sm, D=D, BM=64, BN=64, num_warps=4, num_stages=3)
        return dq, dk, dv


def run(inputs):
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    # the kernels index a contiguous [B, H, L, D] layout: take the copy only when the strides say the input is not one
    B, H, L, D = q.shape
    if q.stride() != (H * L * D, L * D, D, 1):
        q = q.contiguous()
    B, H, L, D = k.shape
    if k.stride() != (H * L * D, L * D, D, 1):
        k = k.contiguous()
    B, H, L, D = v.shape
    if v.stride() != (H * L * D, L * D, D, 1):
        v = v.contiguous()
    if q.shape[-1] == 128 or q.shape[-1] == 64:
        return Attn.apply(q, k, v)
    return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
