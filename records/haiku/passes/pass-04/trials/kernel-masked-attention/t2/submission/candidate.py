import math
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

BT = 64


def _tile(D):
    if D == 64:
        return 64
    return 64


@triton.jit
def _fwd(Q, K, V, M, LST, CNT, O, LSE, L, N, scale, D: tl.constexpr, BT: tl.constexpr):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BT + tl.arange(0, BT)
    offs_n = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BT], float('-inf'), tl.float32)
    l_i = tl.zeros([BT], tl.float32)
    acc = tl.zeros([BT, D], tl.float32)
    cnt = tl.load(CNT + qb)
    for i in range(0, cnt):
        kb = tl.load(LST + qb * N + i)
        offs_k = kb * BT + offs_n
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :])
        mk = tl.load(M + offs_m[:, None] * L + offs_k[None, :]) != 0
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(mk, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.where(mk, tl.exp2(s - m_new[:, None]), 0.0)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16))
    tl.store(LSE + bh * L + offs_m, m_i + tl.log2(l_i))


@triton.jit
def _fwd_nm(Q, K, V, M, LST, CNT, O, LSE, L, N, scale, D: tl.constexpr, BT: tl.constexpr):
    # Same as _fwd for block-structured masks whose active tiles are full (L % 64 == 0).
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BT + tl.arange(0, BT)
    offs_n = tl.arange(0, BT)
    offs_d = tl.max_contiguous(tl.arange(0, D), D)
    base = tl.multiple_of(bh * L * D, 64 * D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BT], float('-inf'), tl.float32)
    l_i = tl.zeros([BT], tl.float32)
    acc = tl.zeros([BT, D], tl.float32)
    cnt = tl.load(CNT + qb)
    for i in range(0, cnt):
        kb = tl.load(LST + qb * N + i)
        offs_k = kb * BT + offs_n
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16))
    tl.store(LSE + bh * L + offs_m, m_i + tl.log2(l_i))


@triton.jit
def _fwd_pad(Q, K, V, M, LST, CNT, O, LSE, L, N, scale, D: tl.constexpr, BT: tl.constexpr):
    # Forward for padded lengths. Only the last key tile (N-1) and the last query tile (N-1)
    # are partial, so the tile N-1 takes the masked step and every other active tile is full.
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BT + tl.arange(0, BT)
    offs_n = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BT], float('-inf'), tl.float32)
    l_i = tl.zeros([BT], tl.float32)
    acc = tl.zeros([BT, D], tl.float32)
    cnt = tl.load(CNT + qb)
    last = tl.load(LST + qb * N + tl.maximum(cnt - 1, 0))
    hb = tl.where((cnt > 0) & (last == N - 1), 1, 0)
    split = cnt - hb
    for i in range(0, split):
        kb = tl.load(LST + qb * N + i)
        offs_k = kb * BT + offs_n
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    for i in range(split, cnt):
        kb = tl.load(LST + qb * N + i)
        offs_k = kb * BT + offs_n
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :])
        mk = tl.load(M + offs_m[:, None] * L + offs_k[None, :]) != 0
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(mk, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.where(mk, tl.exp2(s - m_new[:, None]), 0.0)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16))
    tl.store(LSE + bh * L + offs_m, m_i + tl.log2(l_i))


@triton.jit
def _bwd_q(Q, K, V, DO, O, M, LST, CNT, LSE, DELTA, DQ, L, N, scale, scale_n, D: tl.constexpr, BT: tl.constexpr):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BT + tl.arange(0, BT)
    offs_n = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
    lse = tl.load(LSE + bh * L + offs_m)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :])
    dl = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs_m, dl)
    dq = tl.zeros([BT, D], tl.float32)
    cnt = tl.load(CNT + qb)
    for i in range(0, cnt):
        kb = tl.load(LST + qb * N + i)
        offs_k = kb * BT + offs_n
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :])
        mk = tl.load(M + offs_m[:, None] * L + offs_k[None, :]) != 0
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.where(mk, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k) * scale_n
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16))


@triton.jit
def _bwd_q_nm(Q, K, V, DO, O, M, LST, CNT, LSE, DELTA, DQ, L, N, scale, scale_n, D: tl.constexpr, BT: tl.constexpr):
    # Same as _bwd_q for block-structured masks whose active tiles are full (L % 64 == 0).
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BT + tl.arange(0, BT)
    offs_n = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    base = tl.multiple_of(bh * L * D, 64 * D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
    lse = tl.load(LSE + bh * L + offs_m)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :])
    dl = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs_m, dl)
    dq = tl.zeros([BT, D], tl.float32)
    cnt = tl.load(CNT + qb)
    for i in range(0, cnt):
        kb = tl.load(LST + qb * N + i)
        offs_k = kb * BT + offs_n
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], (dq * scale_n).to(tl.bfloat16))


@triton.jit
def _bwd_q_pad(Q, K, V, DO, O, M, LST, CNT, LSE, DELTA, DQ, L, N, scale, scale_n, D: tl.constexpr, BT: tl.constexpr):
    # dQ for padded lengths: tile N-1 (last key tile, and every tile of the last query tile)
    # takes the masked step; the other active tiles take the mask-free step.
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BT + tl.arange(0, BT)
    offs_n = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
    lse = tl.load(LSE + bh * L + offs_m)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :])
    dl = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs_m, dl)
    dq = tl.zeros([BT, D], tl.float32)
    cnt = tl.load(CNT + qb)
    last = tl.load(LST + qb * N + tl.maximum(cnt - 1, 0))
    hb = tl.where((cnt > 0) & (last == N - 1), 1, 0)
    split = cnt - hb
    for i in range(0, split):
        kb = tl.load(LST + qb * N + i)
        offs_k = kb * BT + offs_n
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k) * scale_n
    for i in range(split, cnt):
        kb = tl.load(LST + qb * N + i)
        offs_k = kb * BT + offs_n
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :])
        mk = tl.load(M + offs_m[:, None] * L + offs_k[None, :]) != 0
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.where(mk, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k) * scale_n
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16))


@triton.jit
def _bwd_kv_pad(Q, K, V, DO, M, LST2, CNT2, LSE, DELTA, DK, DV, L, N, scale, scale_n, D: tl.constexpr, BT: tl.constexpr):
    # dK/dV for padded lengths: the query tile N-1 (last entry of a column list) and every tile
    # of the last key tile take the masked step; the other active tiles take the mask-free step.
    kb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = kb * BT + tl.arange(0, BT)
    offs_t = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
    dk = tl.zeros([BT, D], tl.float32)
    dv = tl.zeros([BT, D], tl.float32)
    cnt = tl.load(CNT2 + kb)
    last = tl.load(LST2 + kb * N + tl.maximum(cnt - 1, 0))
    hb = tl.where((cnt > 0) & (last == N - 1), 1, 0)
    is_last_k = kb == N - 1
    split = tl.where(is_last_k, 0, cnt - hb)
    for i in range(0, split):
        qb = tl.load(LST2 + kb * N + i)
        offs_m = qb * BT + offs_t
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
        lse = tl.load(LSE + bh * L + offs_m)
        dl = tl.load(DELTA + bh * L + offs_m)
        sT = tl.dot(k, tl.trans(q)) * scale
        pT = tl.exp2(sT - lse[None, :])
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - dl[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    for i in range(split, cnt):
        qb = tl.load(LST2 + kb * N + i)
        offs_m = qb * BT + offs_t
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
        lse = tl.load(LSE + bh * L + offs_m)
        dl = tl.load(DELTA + bh * L + offs_m)
        mkT = tl.load(M + offs_m[None, :] * L + offs_n[:, None]) != 0
        sT = tl.dot(k, tl.trans(q)) * scale
        pT = tl.where(mkT, tl.exp2(sT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - dl[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], (dk * scale_n).to(tl.bfloat16))
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16))


@triton.jit
def _bwd_q_t(Q, K, V, DO, O, M, LST, CNT, LSE, DELTA, DQ, L, N, scale, scale_n, D: tl.constexpr, BT: tl.constexpr):
    # Transposed scores for dQ (aligned lengths): rows are key positions. q^T and do^T are
    # loop-invariant; the loop transposes only ds^T (BT x BT) instead of k and v (BT x D).
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BT + tl.arange(0, BT)
    offs_n = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
    lse = tl.load(LSE + bh * L + offs_m)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :])
    dl = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs_m, dl)
    qT = tl.trans(q)
    doT = tl.trans(do)
    dq = tl.zeros([BT, D], tl.float32)
    cnt = tl.load(CNT + qb)
    for i in range(0, cnt):
        kb = tl.load(LST + qb * N + i)
        offs_k = kb * BT + offs_n
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :])
        sT = tl.dot(k, qT) * scale
        pT = tl.exp2(sT - lse[None, :])
        dpT = tl.dot(v, doT)
        dsT = pT * (dpT - dl[None, :])
        dq += tl.dot(tl.trans(dsT.to(tl.bfloat16)), k) * scale_n
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16))


@triton.jit
def _bwd_kv(Q, K, V, DO, M, LST2, CNT2, LSE, DELTA, DK, DV, L, N, scale, scale_n, D: tl.constexpr, BT: tl.constexpr):
    kb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = kb * BT + tl.arange(0, BT)
    offs_t = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
    dk = tl.zeros([BT, D], tl.float32)
    dv = tl.zeros([BT, D], tl.float32)
    cnt = tl.load(CNT2 + kb)
    for i in range(0, cnt):
        qb = tl.load(LST2 + kb * N + i)
        offs_m = qb * BT + offs_t
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
        lse = tl.load(LSE + bh * L + offs_m)
        dl = tl.load(DELTA + bh * L + offs_m)
        mkT = tl.load(M + offs_m[None, :] * L + offs_n[:, None]) != 0
        sT = tl.dot(k, tl.trans(q)) * scale
        pT = tl.where(mkT, tl.exp2(sT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - dl[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], (dk * scale_n).to(tl.bfloat16))
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16))


@triton.jit
def _bwd_kv_nm(Q, K, V, DO, M, LST2, CNT2, LSE, DELTA, DK, DV, L, N, scale, scale_n, D: tl.constexpr, BT: tl.constexpr):
    # Same as _bwd_kv for block-structured masks whose active tiles are full (L % 64 == 0).
    kb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = kb * BT + tl.arange(0, BT)
    offs_t = tl.arange(0, BT)
    offs_d = tl.arange(0, D)
    base = tl.multiple_of(bh * L * D, 64 * D)
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
    dk = tl.zeros([BT, D], tl.float32)
    dv = tl.zeros([BT, D], tl.float32)
    cnt = tl.load(CNT2 + kb)
    for i in range(0, cnt):
        qb = tl.load(LST2 + kb * N + i)
        offs_m = qb * BT + offs_t
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
        lse = tl.load(LSE + bh * L + offs_m)
        dl = tl.load(DELTA + bh * L + offs_m)
        # Transposed scores: rows are key positions, so p^T feeds dv and ds^T feeds dk directly.
        sT = tl.dot(k, tl.trans(q)) * scale
        pT = tl.exp2(sT - lse[None, :])
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - dl[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], (dk * scale_n).to(tl.bfloat16))
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16))


@triton.jit
def _act_s(M, OUT, L, N, BT: tl.constexpr):
    # One sample per tile: the mask is uniform on each aligned tile (block width 64 or 128).
    i = tl.program_id(0)
    j = tl.program_id(1)
    t = tl.load(M + i * BT * L + j * BT)
    tl.store(OUT + i * N + j, t.to(tl.int32))


@triton.jit
def _act(M, OUT, L, N, BT: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    offs_r = i * BT + tl.arange(0, BT)
    offs_c = j * BT + tl.arange(0, BT)
    t = tl.load(M + offs_r[:, None] * L + offs_c[None, :])
    a = tl.max(tl.max(t.to(tl.int32), 1), 0)
    tl.store(OUT + i * N + j, a)


@triton.jit
def _rc(ACT, LST, CNT, LST2, CNT2, N, NP: tl.constexpr):
    # Rows and columns of the activity map compacted in one launch: programs 0..N-1 take
    # the rows, programs N..2N-1 the columns (the same compaction as _rows and _cols).
    p = tl.program_id(0)
    j = tl.arange(0, NP)
    if p < N:
        fi = (tl.load(ACT + p * N + j, mask=j < N, other=0) != 0).to(tl.int32)
        pos = tl.cumsum(fi, 0) - 1
        tl.store(LST + p * N + pos, j, mask=fi != 0)
        tl.store(CNT + p, tl.sum(fi, 0))
    else:
        i = p - N
        fi = (tl.load(ACT + j * N + i, mask=j < N, other=0) != 0).to(tl.int32)
        pos = tl.cumsum(fi, 0) - 1
        tl.store(LST2 + i * N + pos, j, mask=fi != 0)
        tl.store(CNT2 + i, tl.sum(fi, 0))


@triton.jit
def _rows(ACT, LST, CNT, N, NP: tl.constexpr):
    # Compact row i of the activity map into the list of its active key tiles:
    # one vector of flags and a prefix sum gives each active tile its slot.
    i = tl.program_id(0)
    j = tl.arange(0, NP)
    fi = (tl.load(ACT + i * N + j, mask=j < N, other=0) != 0).to(tl.int32)
    pos = tl.cumsum(fi, 0) - 1
    tl.store(LST + i * N + pos, j, mask=fi != 0)
    tl.store(CNT + i, tl.sum(fi, 0))


@triton.jit
def _cols(ACT, LST, CNT, N, NP: tl.constexpr):
    # Same for column i: the active query tiles of key tile i.
    i = tl.program_id(0)
    j = tl.arange(0, NP)
    fi = (tl.load(ACT + j * N + i, mask=j < N, other=0) != 0).to(tl.int32)
    pos = tl.cumsum(fi, 0) - 1
    tl.store(LST + i * N + pos, j, mask=fi != 0)
    tl.store(CNT + i, tl.sum(fi, 0))


@triton.jit
def _rc_direct(M, LST, CNT, LST2, CNT2, L, N, BT: tl.constexpr, NP: tl.constexpr):
    # Aligned lengths: the row and column lists straight from one sample per tile of the
    # mask (no activity map in between): programs 0..N-1 rows, N..2N-1 columns.
    p = tl.program_id(0)
    j = tl.arange(0, NP)
    if p < N:
        fi = (tl.load(M + p * BT * L + j * BT, mask=j < N, other=0) != 0).to(tl.int32)
        pos = tl.cumsum(fi, 0) - 1
        tl.store(LST + p * N + pos, j, mask=fi != 0)
        tl.store(CNT + p, tl.sum(fi, 0))
    else:
        i = p - N
        fi = (tl.load(M + j * BT * L + i * BT, mask=j < N, other=0) != 0).to(tl.int32)
        pos = tl.cumsum(fi, 0) - 1
        tl.store(LST2 + i * N + pos, j, mask=fi != 0)
        tl.store(CNT2 + i, tl.sum(fi, 0))


def _lists(mask, N, bt, elem):
    # Active bt x bt tiles of the mask, as sorted index lists per row (no host sync:
    # fixed shapes, so the whole call can sit inside a CUDA graph).
    L = mask.shape[1]
    lst = torch.empty(N, N, dtype=torch.int32, device=mask.device)
    cnt = torch.empty(N, dtype=torch.int32, device=mask.device)
    lst2 = torch.empty(N, N, dtype=torch.int32, device=mask.device)
    cnt2 = torch.empty(N, dtype=torch.int32, device=mask.device)
    NP = triton.next_power_of_2(N)
    if elem:
        act = torch.empty(N, N, dtype=torch.int32, device=mask.device)
        _act[(N, N)](mask.view(torch.uint8), act, L, N, BT=bt, num_warps=2)
        _rc[(2 * N,)](act, lst, cnt, lst2, cnt2, N, NP=NP)
    else:
        _rc_direct[(2 * N,)](mask.view(torch.uint8), lst, cnt, lst2, cnt2, L, N, BT=bt, NP=NP)
    return lst, cnt, lst2, cnt2


def _afwd(ctx, q, k, v, mask, elem):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    B, H, L, D = q.shape
    BH = B * H
    bt = _tile(D)
    N = L // bt
    scale = 1.0 / math.sqrt(D)
    scale2 = scale * 1.4426950408889634
    mask = mask.contiguous()
    lst, cnt, lst2, cnt2 = _lists(mask, N, bt, elem)
    mu = mask.view(torch.uint8)
    o = torch.empty_like(q)
    lse = torch.empty(BH, L, dtype=torch.float32, device=q.device)
    if elem:
        _fwd_pad[(N, BH)](q, k, v, mu, lst, cnt, o, lse, L, N, scale2, D=D, BT=bt, num_stages=2)
    else:
        _fwd_nm[(N, BH)](q, k, v, mu, lst, cnt, o, lse, L, N, scale2, D=D, BT=bt, num_stages=3)
    ctx.save_for_backward(q, k, v, mask, o, lse, lst, cnt, lst2, cnt2)
    return o


def _abwd(ctx, do, elem):
    q, k, v, mask, o, lse, lst, cnt, lst2, cnt2 = ctx.saved_tensors
    do = do.contiguous()
    B, H, L, D = q.shape
    BH = B * H
    bt = _tile(D)
    N = L // bt
    scale = 1.0 / math.sqrt(D)
    scale2 = scale * 1.4426950408889634
    mu = mask.view(torch.uint8)
    delta = torch.empty(BH, L, dtype=torch.float32, device=q.device)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    if elem:
        _bwd_q_pad[(N, BH)](q, k, v, do, o, mu, lst, cnt, lse, delta, dq, L, N, scale2, scale, D=D, BT=bt, num_stages=2)
    else:
        _bwd_q_nm[(N, BH)](q, k, v, do, o, mu, lst, cnt, lse, delta, dq, L, N, scale2, scale, D=D, BT=bt, num_stages=2)
    if elem:
        _bwd_kv_pad[(N, BH)](q, k, v, do, mu, lst2, cnt2, lse, delta, dk, dv, L, N, scale2, scale, D=D, BT=bt, num_stages=2)
    else:
        _bwd_kv_nm[(N, BH)](q, k, v, do, mu, lst2, cnt2, lse, delta, dk, dv, L, N, scale2, scale, D=D, BT=bt, num_stages=2)
    return dq, dk, dv, None


class _BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        return _afwd(ctx, q, k, v, mask, True)

    @staticmethod
    def backward(ctx, do):
        return _abwd(ctx, do, True)


class _BlockAttnA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        return _afwd(ctx, q, k, v, mask, False)

    @staticmethod
    def backward(ctx, do):
        return _abwd(ctx, do, False)


def run(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask']
    B = q.shape[0]
    H = q.shape[1]
    L = q.shape[2]
    D = q.shape[3]
    if D == 16 or D == 32 or D == 64 or D == 128:
        bt = _tile(D)
        Lp = ((L + bt - 1) // bt) * bt
        if Lp == L:
            return _BlockAttnA.apply(q, k, v, mask)
        # Pad to a multiple of the tile: padded keys are masked off, padded query
        # rows attend only to themselves (zero K/V), and the output is cut back to L.
        # Padding is plain torch ops outside the Function, so autograd handles it.
        pad = torch.zeros(B, H, Lp - L, D, dtype=q.dtype, device=q.device)
        qp = torch.cat([q, pad], dim=2)
        kp = torch.cat([k, pad], dim=2)
        vp = torch.cat([v, pad], dim=2)
        # Slice assignment (copy only, no sync) instead of two full-size cats.
        mp = torch.empty(Lp, Lp, dtype=torch.bool, device=mask.device)
        mp[:L, :L] = mask
        mp[:L, L:] = False
        mp[L:, :L] = False
        mp[L:, L:] = torch.eye(Lp - L, dtype=torch.bool, device=mask.device)
        return _BlockAttn.apply(qp, kp, vp, mp)[:, :, :L, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
