import math

import torch
import triton
import triton.language as tl

# Causal flash attention, Triton forward and backward. Inputs are contiguous BF16 [B, H, L, D].
# The statement's mask is the lower-triangular causal mask, so the kernels build causality themselves.
# Blocks wholly below the diagonal run without masks; only diagonal blocks build the causal mask.
# Scores are kept in base-2 units (scale includes log2(e)); LSE is in the same units.


@triton.jit
def _fwd(Q, K, V, O, LSE, H, L, sqb, sqh, sqm, skb, skh, skn, svb, svh, svn, sob, soh, som, scale,
         BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    full_end = ((m0 + 1) // BN) * BN
    for start_n in range(0, full_end, BN):
        offs_nn = start_n + offs_n
        k = tl.load(K + b * skb + h * skh + offs_nn[:, None] * D + offs_d[None, :], mask=offs_nn[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + b * svb + h * svh + offs_nn[:, None] * D + offs_d[None, :], mask=offs_nn[:, None] < L, other=0.0)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    hi = tl.minimum(m0 + BM, L)
    for start_n in range(full_end, hi, BN):
        offs_nn = start_n + offs_n
        k = tl.load(K + b * skb + h * skh + offs_nn[:, None] * D + offs_d[None, :], mask=offs_nn[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_m[:, None] >= offs_nn[None, :]) & (offs_nn[None, :] < L)
        s = tl.where(valid, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + b * svb + h * svh + offs_nn[:, None] * D + offs_d[None, :], mask=offs_nn[:, None] < L, other=0.0)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + b * sob + h * soh + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=offs_m[:, None] < L)
    tl.store(LSE + bh * L + offs_m, lse, mask=offs_m < L)


@triton.jit
def _delta(O, DO, DELTA, H, L, so_b, so_h, so_m, sdo_b, sdo_h, sdo_m, BM: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    o = tl.load(O + b * so_b + h * so_h + offs_m[:, None] * so_m + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0).to(tl.float32)
    do = tl.load(DO + b * sdo_b + h * sdo_h + offs_m[:, None] * sdo_m + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0).to(tl.float32)
    tl.store(DELTA + bh * L + offs_m, tl.sum(o * do, 1), mask=offs_m < L)


@triton.jit
def _bwd_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV, H, L, sqb, sqh, sqm, skb, skh, skn, svb, svh, svn,
              sdob, sdoh, sdom, sm, scale, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    lo = pid_n * BN
    offs_n = lo + tl.arange(0, BN)
    offs_m0 = tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    k = tl.load(K + b * skb + h * skh + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    v = tl.load(V + b * svb + h * svh + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    # Query blocks that reach into the key block's diagonal: masked.
    for start_m in range(lo, tl.minimum(lo + BN, L), BM):
        offs_m = start_m + offs_m0
        q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        do = tl.load(DO + b * sdob + h * sdoh + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < L) & (offs_n[None, :] < L)
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    # Query blocks wholly after the key block: no mask. Rows past L load as zero and add nothing.
    for start_m in range(lo + ((BN + BM - 1) // BM) * BM, L, BM):
        offs_m = start_m + offs_m0
        q = tl.load(tl.make_block_ptr(Q + b * sqb + h * sqh, (L, D), (D, 1), (start_m, 0), (BM, D), (1, 0)), boundary_check=(0,), padding_option="zero")
        do = tl.load(tl.make_block_ptr(DO + b * sdob + h * sdoh, (L, D), (D, 1), (start_m, 0), (BM, D), (1, 0)), boundary_check=(0,), padding_option="zero")
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    dk = dk * sm
    tl.store(DK + b * skb + h * skh + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=offs_n[:, None] < L)
    tl.store(DV + b * skb + h * skh + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=offs_n[:, None] < L)


@triton.jit
def _bwd_dq(Q, K, V, DO, O, LSE, DELTA, DQ, H, L, sqb, sqh, sqm, skb, skh, skn, svb, svh, svn,
            sdob, sdoh, sdom, sm, scale, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    do = tl.load(DO + b * sdob + h * sdoh + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    o = tl.load(O + b * sdob + h * sdoh + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
    # Delta for this query block, written for the dK/dV kernel that runs after this one.
    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs_m, delta, mask=offs_m < L)
    dq = tl.zeros([BM, D], tl.float32)
    full_end = ((m0 + 1) // BN) * BN
    for start_n in range(0, full_end, BN):
        offs_nn = start_n + offs_n0
        k = tl.load(K + b * skb + h * skh + offs_nn[:, None] * D + offs_d[None, :], mask=offs_nn[:, None] < L, other=0.0)
        v = tl.load(V + b * svb + h * svh + offs_nn[:, None] * D + offs_d[None, :], mask=offs_nn[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    hi = tl.minimum(m0 + BM, L)
    for start_n in range(full_end, hi, BN):
        offs_nn = start_n + offs_n0
        k = tl.load(K + b * skb + h * skh + offs_nn[:, None] * D + offs_d[None, :], mask=offs_nn[:, None] < L, other=0.0)
        v = tl.load(V + b * svb + h * svh + offs_nn[:, None] * D + offs_d[None, :], mask=offs_nn[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_m[:, None] >= offs_nn[None, :]) & (offs_m[:, None] < L) & (offs_nn[None, :] < L)
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm
    tl.store(DQ + b * sqb + h * sqh + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=offs_m[:, None] < L)


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B, H, L, D = q.shape
        o = torch.empty_like(q)
        lse = torch.empty((B, H, L), device=q.device, dtype=torch.float32)
        sm = 1.0 / math.sqrt(D)
        scale = sm * 1.4426950408889634
        if D == 64:
            BM, BN, nw, ns = 64, 64, 4, 3
        else:
            BM, BN, nw, ns = 128, 64, 8, 3
        grid = (triton.cdiv(L, BM), B * H)
        _fwd[grid](q, k, v, o, lse, H, L,
                   q.stride(0), q.stride(1), q.stride(2),
                   k.stride(0), k.stride(1), k.stride(2),
                   v.stride(0), v.stride(1), v.stride(2),
                   o.stride(0), o.stride(1), o.stride(2),
                   scale, BM=BM, BN=BN, D=D, num_warps=nw, num_stages=ns)
        ctx.save_for_backward(q, k, v, o, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        B, H, L, D = q.shape
        do = do.contiguous()
        delta = torch.empty((B, H, L), device=q.device, dtype=torch.float32)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        sm = 1.0 / math.sqrt(D)
        scale = sm * 1.4426950408889634
        if D == 64:
            BM1, BN1, nw1, ns1 = 64, 64, 4, 3
            BM2, BN2, nw2, ns2 = 64, 64, 4, 3
        else:
            BM1, BN1, nw1, ns1 = 64, 64, 4, 3
            BM2, BN2, nw2, ns2 = 128, 64, 8, 3
        # dQ first: it also writes Delta, which the dK/dV kernel reads.
        grid2 = (triton.cdiv(L, BM2), B * H)
        _bwd_dq[grid2](q, k, v, do, o, lse, delta, dq, H, L,
                       q.stride(0), q.stride(1), q.stride(2),
                       k.stride(0), k.stride(1), k.stride(2),
                       v.stride(0), v.stride(1), v.stride(2),
                       do.stride(0), do.stride(1), do.stride(2),
                       sm, scale, BM=BM2, BN=BN2, D=D, num_warps=nw2, num_stages=ns2)
        grid = (triton.cdiv(L, BN1), B * H)
        _bwd_dkdv[grid](q, k, v, do, lse, delta, dk, dv, H, L,
                        q.stride(0), q.stride(1), q.stride(2),
                        k.stride(0), k.stride(1), k.stride(2),
                        v.stride(0), v.stride(1), v.stride(2),
                        do.stride(0), do.stride(1), do.stride(2),
                        sm, scale, BM=BM1, BN=BN1, D=D, num_warps=nw1, num_stages=ns1)
        return dq, dk, dv


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    return _Attn.apply(inputs["q"].contiguous(), inputs["k"].contiguous(), inputs["v"].contiguous())
