import math

import torch
import triton
import triton.language as tl

# Tile configuration per head dimension: (BM, BN, num_warps, num_stages).
# Forward and dQ tile over query rows; dK/dV tiles over key rows.
CFG_FWD_64 = (64, 64, 4, 3)
CFG_FWD_128 = (64, 64, 4, 3)
CFG_DKDV_64 = (128, 64, 4, 2)
CFG_DKDV_128 = (64, 64, 4, 3)
CFG_DQ_64 = (64, 64, 4, 2)
CFG_DQ_128 = (64, 64, 4, 2)
CFG_DELTA = (128, 4)


@triton.jit
def _fwd_kernel(Q, K, V, O, O32, L, T, NM, scale, D: tl.constexpr, BM: tl.constexpr,
                BN: tl.constexpr, SPLIT: tl.constexpr):
    pid_m = NM - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    qmask = offs_m[:, None] < T
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=qmask, other=0.0)
    m_i = tl.full([BM], -1.0e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    # Key blocks entirely below this query tile need no causal mask.
    for start_n in range(0, pid_m * BM, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        # Split P into bf16 high and low parts so the output matches fp32 attention.
        if SPLIT:
            p_hi = p.to(tl.bfloat16)
            p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
            acc += tl.dot(p_hi, v) + tl.dot(p_lo, v)
        else:
            acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    hi = tl.minimum((pid_m + 1) * BM, T)
    for start_n in range(pid_m * BM, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        kv_mask = offs_n[:, None] < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < T)
        s = tl.where(valid, s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(valid, tl.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        if SPLIT:
            p_hi = p.to(tl.bfloat16)
            p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
            acc += tl.dot(p_hi, v) + tl.dot(p_lo, v)
        else:
            acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=qmask)
    tl.store(O32 + base + offs_m[:, None] * D + offs_d[None, :], acc, mask=qmask)
    tl.store(L + bh * T + offs_m, lse, mask=offs_m < T)


@triton.jit
def _delta_kernel(O, DO, DELTA, T, D: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    mask = offs_m[:, None] < T
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=mask, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.store(DELTA + bh * T + offs_m, tl.sum(o * do, 1), mask=offs_m < T)


@triton.jit
def _dkdv_kernel(Q, K, V, DO, L, DELTA, DK, DV, T, scale,
                 D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    kv_mask = offs_n[:, None] < T
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    # Diagonal query blocks (partly masked), then query blocks fully after the key block.
    diag_end = pid_n * BN + ((BN + BM - 1) // BM) * BM
    for start_m in range(pid_n * BN, diag_end, BM):
        offs_m = start_m + tl.arange(0, BM)
        qmask = offs_m[:, None] < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=qmask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=qmask, other=0.0)
        lse = tl.load(L + bh * T + offs_m, mask=offs_m < T, other=0.0)
        dl = tl.load(DELTA + bh * T + offs_m, mask=offs_m < T, other=0.0)
        st = tl.dot(k, tl.trans(q)) * (scale * 1.4426950408889634)
        valid = (offs_m[None, :] >= offs_n[:, None]) & (offs_m[None, :] < T) & (offs_n[:, None] < T)
        pt = tl.exp2(tl.where(valid, st - lse[None, :], -1.0e30))
        dv += tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - dl[None, :])
        dk += tl.dot(dst.to(tl.bfloat16), q)
    for start_m in range(diag_end, T, BM):
        offs_m = start_m + tl.arange(0, BM)
        qmask = offs_m[:, None] < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=qmask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=qmask, other=0.0)
        lse = tl.load(L + bh * T + offs_m, mask=offs_m < T, other=0.0)
        dl = tl.load(DELTA + bh * T + offs_m, mask=offs_m < T, other=0.0)
        st = tl.dot(k, tl.trans(q)) * (scale * 1.4426950408889634)
        pt = tl.exp2(tl.where(offs_m[None, :] < T, st - lse[None, :], -1.0e30))
        dv += tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - dl[None, :])
        dk += tl.dot(dst.to(tl.bfloat16), q)
    dk = dk * scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=kv_mask)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=kv_mask)


@triton.jit
def _dq_kernel(Q, K, V, DO, L, DELTA, DQ, T, NM, scale,
               D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = NM - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    qmask = offs_m[:, None] < T
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=qmask, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=qmask, other=0.0)
    lse = tl.load(L + bh * T + offs_m, mask=offs_m < T, other=0.0)
    dl = tl.load(DELTA + bh * T + offs_m, mask=offs_m < T, other=0.0)
    dq = tl.zeros([BM, D], tl.float32)
    for start_n in range(0, pid_m * BM, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    hi = tl.minimum((pid_m + 1) * BM, T)
    for start_n in range(pid_m * BM, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        kv_mask = offs_n[:, None] < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < T)
        p = tl.exp2(tl.where(valid, s - lse[:, None], -1.0e30))
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=qmask)


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        B, H, T, D = q.shape
        BH = B * H
        scale = 1.0 / math.sqrt(D)
        o = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
        o32 = torch.empty((B, H, T, D), device=q.device, dtype=torch.float32)
        lse = torch.empty((BH, T), device=q.device, dtype=torch.float32)
        if D == 64:
            BM, BN, nw, ns = CFG_FWD_64
        else:
            BM, BN, nw, ns = CFG_FWD_128
        NM = (T + BM - 1) // BM
        split = 1 if T < 4096 else 0
        _fwd_kernel[(NM, BH)](q, k, v, o, o32, lse, T, NM, scale,
                              D=D, BM=BM, BN=BN, SPLIT=split, num_warps=nw, num_stages=ns)
        ctx.save_for_backward(q, k, v, o32, lse)
        return o

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, o32, lse = ctx.saved_tensors
        B, H, T, D = q.shape
        BH = B * H
        scale = 1.0 / math.sqrt(D)
        do = grad_out.contiguous()
        delta = torch.empty((BH, T), device=q.device, dtype=torch.float32)
        dq = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
        dk = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
        dv = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
        DBM, DNW = CFG_DELTA
        _delta_kernel[((T + DBM - 1) // DBM, BH)](o32, do, delta, T, D=D, BM=DBM, num_warps=DNW)
        if D == 64:
            KBM, KBN, knw, kns = CFG_DKDV_64
            QBM, QBN, qnw, qns = CFG_DQ_64
        else:
            KBM, KBN, knw, kns = CFG_DKDV_128
            QBM, QBN, qnw, qns = CFG_DQ_128
        _dkdv_kernel[((T + KBN - 1) // KBN, BH)](q, k, v, do, lse, delta, dk, dv, T, scale,
                                                 D=D, BM=KBM, BN=KBN, num_warps=knw, num_stages=kns)
        NMQ = (T + QBM - 1) // QBM
        _dq_kernel[(NMQ, BH)](q, k, v, do, lse, delta, dq, T, NMQ, scale,
                              D=D, BM=QBM, BN=QBN, num_warps=qnw, num_stages=qns)
        return dq, dk, dv


def run(inputs):
    return _CausalAttention.apply(inputs["q"], inputs["k"], inputs["v"])
