import math
import torch
from torch.nn import functional as F
import triton
import triton.language as tl

BM = 64
BN = 64
TB = 64
LOG2E = 1.4426950408889634


@triton.jit
def _blk(M, BLK, PR, PC, T, NK, NQ, BAD, TM: tl.constexpr, TN: tl.constexpr):
    bd = tl.load(BAD)
    qb = tl.program_id(0)
    kb = tl.program_id(1)
    if bd == 1:
        offs_m = qb * TM + tl.arange(0, TM)
        offs_n = kb * TN + tl.arange(0, TN)
        mk = tl.load(M + offs_m[:, None] * T + offs_n[None, :], mask=(offs_m[:, None] < T) & (offs_n[None, :] < T), other=0).to(tl.int64)
        act = tl.max(tl.max(mk.to(tl.int32), 1), 0)
        cols = tl.arange(0, TN).to(tl.int64)
        rows = tl.arange(0, TM).to(tl.int64)
        rw = tl.sum(mk << cols[None, :], 1)
        cw = tl.sum(mk << rows[:, None], 0)
        tl.store(BLK + qb * NK + kb, act)
        tl.store(PR + (qb * NK + kb) * TM + tl.arange(0, TM), rw)
        tl.store(PC + (kb * NQ + qb) * TN + tl.arange(0, TN), cw)


@triton.jit
def _compact2(BLK, IDX2, CNT2, BAD, N, NP: tl.constexpr):
    p = tl.program_id(0)
    sel = p // N
    r = p - sel * N
    j = tl.arange(0, NP)
    valid = j < N
    bd = tl.load(BAD)
    off = tl.where(sel == 0, r * N + j, j * N + r)
    a = tl.load(BLK + off, mask=valid, other=0).to(tl.int32) * bd
    pos = tl.cumsum(a, 0) - 1
    tl.store(IDX2 + (sel * N + r) * N + pos, j, mask=(a != 0) & valid)
    tl.store(CNT2 + sel * N + r, tl.sum(a, 0))


# ---- 128-wide path: exact only when every 128x128 tile of the mask is uniform ----

@triton.jit
def _detect128(M, BAD, T, TB: tl.constexpr):
    qb = tl.program_id(0)
    kb = tl.program_id(1)
    offs_m = qb * TB + tl.arange(0, TB)
    offs_n = kb * TB + tl.arange(0, TB)
    valid = (offs_m[:, None] < T) & (offs_n[None, :] < T)
    v = tl.load(M + offs_m[:, None] * T + offs_n[None, :], mask=valid, other=0).to(tl.int32)
    mx = tl.max(tl.max(tl.where(valid, v, 0), 1), 0)
    mn = tl.min(tl.min(tl.where(valid, v, 1), 1), 0)
    if mx != mn:
        tl.store(BAD, 1)


@triton.jit
def _prep(M, BAD, IDX2, CNT2, T, N, TB: tl.constexpr, NP: tl.constexpr):
    p = tl.program_id(0)
    if p < N * N:
        dqb = p // N
        dkb = p - dqb * N
        doffm = dqb * TB + tl.arange(0, TB)
        doffn = dkb * TB + tl.arange(0, TB)
        dvalid = (doffm[:, None] < T) & (doffn[None, :] < T)
        dv = tl.load(M + doffm[:, None] * T + doffn[None, :], mask=dvalid, other=0).to(tl.int32)
        dmx = tl.max(tl.max(tl.where(dvalid, dv, 0), 1), 0)
        dmn = tl.min(tl.min(tl.where(dvalid, dv, 1), 1), 0)
        if dmx != dmn:
            tl.store(BAD, 1)
    else:
        psel = (p - N * N) // N
        pr = (p - N * N) - psel * N
        pj = tl.arange(0, NP)
        pvalid = pj < N
        poff = tl.where(psel == 0, (pr * TB) * T + pj * TB, (pj * TB) * T + pr * TB)
        pa = tl.load(M + poff, mask=pvalid, other=0).to(tl.int32)
        ppos = tl.cumsum(pa, 0) - 1
        tl.store(IDX2 + (psel * N + pr) * N + ppos, pj, mask=(pa != 0) & pvalid)
        tl.store(CNT2 + psel * N + pr, tl.sum(pa, 0))


@triton.jit
def _plan128(M, IDX2, CNT2, T, N, TB: tl.constexpr, NP: tl.constexpr):
    p = tl.program_id(0)
    sel = p // N
    r = p - sel * N
    j = tl.arange(0, NP)
    valid = j < N
    off = tl.where(sel == 0, (r * TB) * T + j * TB, (j * TB) * T + r * TB)
    a = tl.load(M + off, mask=valid, other=0).to(tl.int32)
    pos = tl.cumsum(a, 0) - 1
    tl.store(IDX2 + (sel * N + r) * N + pos, j, mask=(a != 0) & valid)
    tl.store(CNT2 + sel * N + r, tl.sum(a, 0))


@triton.jit
def _fwd128(Q, K, V, O, L, IDX, CNT, BAD, T, s2, NB, D: tl.constexpr, TB: tl.constexpr, AL: tl.constexpr):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    bd = tl.load(BAD)
    offs_m = qb * TB + tl.arange(0, TB)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    rows_ok = offs_m < T
    if AL:
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    else:
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=rows_ok[:, None], other=0.0)
    m_i = tl.full([TB], -1e30, tl.float32)
    l_i = tl.zeros([TB], tl.float32)
    acc = tl.zeros([TB, D], tl.float32)
    cnt = tl.load(CNT + qb) * (1 - bd)
    for t in range(0, cnt):
        kb = tl.load(IDX + qb * NB + t)
        offs_n = kb * TB + tl.arange(0, TB)
        if AL:
            k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
            v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
            s = tl.dot(q, tl.trans(k)) * s2
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp2(s - m_new[:, None])
        else:
            cols_ok = offs_n < T
            k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=cols_ok[:, None], other=0.0)
            v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=cols_ok[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * s2
            s = tl.where(cols_ok[None, :], s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.where(cols_ok[None, :], tl.exp2(s - m_new[:, None]), 0.0)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = acc / l_i[:, None]
    ok = rows_ok & (bd == 0)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], o.to(tl.bfloat16), mask=ok[:, None])
    tl.store(L + bh * T + offs_m, m_i + tl.log2(l_i), mask=ok)


@triton.jit
def _bwd_dkdv128(Q, K, V, DO, L, DL, IDXT, CNTT, BAD, DK, DV, DS, T, scale, s2, NB, D: tl.constexpr, TB: tl.constexpr, AL: tl.constexpr):
    kb = tl.program_id(0)
    bh = tl.program_id(1)
    bd = tl.load(BAD)
    offs_n = kb * TB + tl.arange(0, TB)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    cols_ok = offs_n < T
    if AL:
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
    else:
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=cols_ok[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=cols_ok[:, None], other=0.0)
    dk = tl.zeros([TB, D], tl.float32)
    dv = tl.zeros([TB, D], tl.float32)
    cnt = tl.load(CNTT + kb) * (1 - bd)
    offs_rl = tl.arange(0, TB)
    offs_cl = tl.arange(0, TB)
    for t in range(0, cnt):
        qb = tl.load(IDXT + kb * NB + t)
        offs_m = qb * TB + tl.arange(0, TB)
        if AL:
            q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
            do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
            lse = tl.load(L + bh * T + offs_m)
            dlt = tl.load(DL + bh * T + offs_m)
            sT = tl.dot(k, tl.trans(q)) * s2
            pT = tl.exp2(sT - lse[None, :])
        else:
            rows_ok = offs_m < T
            q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=rows_ok[:, None], other=0.0)
            do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=rows_ok[:, None], other=0.0)
            lse = tl.load(L + bh * T + offs_m, mask=rows_ok, other=0.0)
            dlt = tl.load(DL + bh * T + offs_m, mask=rows_ok, other=0.0)
            sT = tl.dot(k, tl.trans(q)) * s2
            pT = tl.where(cols_ok[:, None] & rows_ok[None, :], tl.exp2(sT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - dlt[None, :])
        dsb = dsT.to(tl.bfloat16)
        slot = (bh.to(tl.int64) * NB + qb.to(tl.int64)) * NB + kb.to(tl.int64)
        tl.store(DS + slot * (TB * TB) + offs_rl[:, None] * TB + offs_cl[None, :], dsb, eviction_policy="evict_first")
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    dk = dk * scale
    ok = cols_ok & (bd == 0)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=ok[:, None])
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=ok[:, None])


@triton.jit
def _bwd_dq128(K, DS, DQ, IDX, CNT, BAD, T, scale, NB, D: tl.constexpr, TB: tl.constexpr, AL: tl.constexpr):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    bd = tl.load(BAD)
    offs_m = qb * TB + tl.arange(0, TB)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    rows_ok = offs_m < T
    dq = tl.zeros([TB, D], tl.float32)
    cnt = tl.load(CNT + qb) * (1 - bd)
    offs_rl = tl.arange(0, TB)
    offs_cl = tl.arange(0, TB)
    for t in range(0, cnt):
        kb = tl.load(IDX + qb * NB + t)
        offs_n = kb * TB + tl.arange(0, TB)
        if AL:
            k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        else:
            cols_ok = offs_n < T
            k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=cols_ok[:, None], other=0.0)
        slot = (bh.to(tl.int64) * NB + qb.to(tl.int64)) * NB + kb.to(tl.int64)
        ds = tl.load(DS + slot * (TB * TB) + offs_rl[:, None] * TB + offs_cl[None, :], eviction_policy="evict_first")
        dq += tl.dot(tl.trans(ds), k)
    dq = dq * scale
    ok = rows_ok & (bd == 0)
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=ok[:, None])


# ---- 64-wide path (general masks, bit-packed tiles) ----

@triton.jit
def _fwd(Q, K, V, O, L, PR, IDX, CNT, BAD, T, s2, NK, D: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    bd = tl.load(BAD)
    offs_m = qb * TM + tl.arange(0, TM)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    rows_ok = offs_m < T
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=rows_ok[:, None], other=0.0)
    m_i = tl.full([TM], -1e30, tl.float32)
    l_i = tl.zeros([TM], tl.float32)
    acc = tl.zeros([TM, D], tl.float32)
    cnt = tl.load(CNT + qb) * bd
    cols = tl.arange(0, TN).to(tl.int64)
    bitc = tl.full([TN], 1, tl.int64) << cols
    for t in range(0, cnt):
        kb = tl.load(IDX + qb * NK + t)
        offs_n = kb * TN + tl.arange(0, TN)
        cols_ok = offs_n < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=cols_ok[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=cols_ok[:, None], other=0.0)
        w = tl.load(PR + (qb * NK + kb) * TM + tl.arange(0, TM))
        mk = (w[:, None] & bitc[None, :]) != 0
        s = tl.dot(q, tl.trans(k)) * s2
        s = tl.where(mk, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.where(mk, tl.exp2(s - m_new[:, None]), 0.0)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = acc / l_i[:, None]
    ok = rows_ok & (bd == 1)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], o.to(tl.bfloat16), mask=ok[:, None])
    tl.store(L + bh * T + offs_m, m_i + tl.log2(l_i), mask=ok)


@triton.jit
def _delta(DO, O, DL, T, D: tl.constexpr, TM: tl.constexpr):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * TM + tl.arange(0, TM)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    rows_ok = offs_m < T
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=rows_ok[:, None], other=0.0)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=rows_ok[:, None], other=0.0)
    tl.store(DL + bh * T + offs_m, tl.sum(do.to(tl.float32) * o.to(tl.float32), 1), mask=rows_ok)


@triton.jit
def _bwd_dkdv(Q, K, V, DO, L, DL, PC, IDXT, CNTT, BAD, DK, DV, DS, T, scale, s2, NQ, NK, D: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr):
    kb = tl.program_id(0)
    bh = tl.program_id(1)
    bd = tl.load(BAD)
    offs_n = kb * TN + tl.arange(0, TN)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    cols_ok = offs_n < T
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=cols_ok[:, None], other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=cols_ok[:, None], other=0.0)
    dk = tl.zeros([TN, D], tl.float32)
    dv = tl.zeros([TN, D], tl.float32)
    cnt = tl.load(CNTT + kb) * bd
    rws = tl.arange(0, TM).to(tl.int64)
    bitr = tl.full([TM], 1, tl.int64) << rws
    offs_rl = tl.arange(0, TM)
    offs_cl = tl.arange(0, TN)
    for t in range(0, cnt):
        qb = tl.load(IDXT + kb * NQ + t)
        offs_m = qb * TM + tl.arange(0, TM)
        rows_ok = offs_m < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=rows_ok[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=rows_ok[:, None], other=0.0)
        lse = tl.load(L + bh * T + offs_m, mask=rows_ok, other=0.0)
        dlt = tl.load(DL + bh * T + offs_m, mask=rows_ok, other=0.0)
        w = tl.load(PC + (kb * NQ + qb) * TN + tl.arange(0, TN))
        mkT = (w[:, None] & bitr[None, :]) != 0
        sT = tl.dot(k, tl.trans(q)) * s2
        pT = tl.where(mkT, tl.exp2(sT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - dlt[None, :])
        dsb = tl.trans(dsT.to(tl.bfloat16))
        slot = (bh.to(tl.int64) * NQ + qb.to(tl.int64)) * NK + kb.to(tl.int64)
        tl.store(DS + slot * (TM * TN) + offs_rl[:, None] * TN + offs_cl[None, :], dsb)
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    dk = dk * scale
    ok = cols_ok & (bd == 1)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=ok[:, None])
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=ok[:, None])


@triton.jit
def _bwd_dq(K, DS, DQ, IDX, CNT, BAD, T, scale, NQ, NK, D: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    bd = tl.load(BAD)
    offs_m = qb * TM + tl.arange(0, TM)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    rows_ok = offs_m < T
    dq = tl.zeros([TM, D], tl.float32)
    cnt = tl.load(CNT + qb) * bd
    offs_rl = tl.arange(0, TM)
    offs_cl = tl.arange(0, TN)
    for t in range(0, cnt):
        kb = tl.load(IDX + qb * NK + t)
        offs_n = kb * TN + tl.arange(0, TN)
        cols_ok = offs_n < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=cols_ok[:, None], other=0.0)
        slot = (bh.to(tl.int64) * NQ + qb.to(tl.int64)) * NK + kb.to(tl.int64)
        ds = tl.load(DS + slot * (TM * TN) + offs_rl[:, None] * TN + offs_cl[None, :])
        dq += tl.dot(ds, k)
    dq = dq * scale
    ok = rows_ok & (bd == 1)
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=ok[:, None])


class _BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pr, pc, idx, cnt, idxt, cntt, idx2, cnt2, idxt2, cntt2, bad, NB):
        BH, T, D = q.shape
        NQ = idx.shape[0]
        NK = idx.shape[1]
        scale = 1.0 / math.sqrt(D)
        s2 = scale * LOG2E
        o = torch.empty_like(q)
        lse = torch.empty((BH, T), dtype=torch.float32, device=q.device)
        _fwd[(NQ, BH)](q, k, v, o, lse, pr, idx, cnt, bad, T, s2, NK, D=D, TM=BM, TN=BN, num_warps=4, num_stages=3)
        _fwd128[(NB, BH)](q, k, v, o, lse, idx2, cnt2, bad, T, s2, NB, D=D, TB=TB, AL=(T % TB == 0), num_warps=4, num_stages=3)
        ctx.save_for_backward(q, k, v, o, lse, pr, pc, idx, cnt, idxt, cntt, idx2, cnt2, idxt2, cntt2, bad)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, pr, pc, idx, cnt, idxt, cntt, idx2, cnt2, idxt2, cntt2, bad = ctx.saved_tensors
        BH, T, D = q.shape
        NQ = idx.shape[0]
        NK = idx.shape[1]
        NB = (T + TB - 1) // TB
        scale = 1.0 / math.sqrt(D)
        s2 = scale * LOG2E
        do = do.contiguous()
        delta = torch.empty((BH, T), dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        nds = max(NQ * NK * BM * BN, NB * NB * TB * TB)
        ds = torch.empty((BH * nds,), dtype=torch.bfloat16, device=q.device)
        _delta[(NQ, BH)](do, o, delta, T, D=D, TM=BM, num_warps=4)
        _bwd_dkdv[(NK, BH)](q, k, v, do, lse, delta, pc, idxt, cntt, bad, dk, dv, ds, T, scale, s2, NQ, NK, D=D, TM=BM, TN=BN, num_warps=4, num_stages=(1 if D == 128 else 2))
        _bwd_dq[(NQ, BH)](k, ds, dq, idx, cnt, bad, T, scale, NQ, NK, D=D, TM=BM, TN=BN, num_warps=4, num_stages=3)
        _bwd_dkdv128[(NB, BH)](q, k, v, do, lse, delta, idxt2, cntt2, bad, dk, dv, ds, T, scale, s2, NB, D=D, TB=TB, AL=(T % TB == 0), num_warps=4, num_stages=2)
        _bwd_dq128[(NB, BH)](k, ds, dq, idx2, cnt2, bad, T, scale, NB, D=D, TB=TB, AL=(T % TB == 0), num_warps=4, num_stages=4)
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None


def _plan(m8, T, bad):
    NK = (T + BN - 1) // BN
    NQ = (T + BM - 1) // BM
    NKP = 1
    while NKP < NK:
        NKP = NKP * 2
    NQP = 1
    while NQP < NQ:
        NQP = NQP * 2
    blk = torch.empty((NQ, NK), dtype=torch.int32, device=m8.device)
    pr = torch.empty((NQ * NK * BM,), dtype=torch.int64, device=m8.device)
    pc = torch.empty((NK * NQ * BN,), dtype=torch.int64, device=m8.device)
    _blk[(NQ, NK)](m8, blk, pr, pc, T, NK, NQ, bad, TM=BM, TN=BN, num_warps=4)
    idx2 = torch.empty((2, NQ, NK), dtype=torch.int32, device=m8.device)
    cnt2 = torch.empty((2, NQ), dtype=torch.int32, device=m8.device)
    _compact2[(2 * NQ,)](blk, idx2, cnt2, bad, NQ, NP=NKP, num_warps=4)
    return pr, pc, idx2[0], cnt2[0], idx2[1], cnt2[1]


def run(inputs):
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask']
    if mask.dim() != 2:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    B, H, T, D = q.shape
    qf = q.contiguous().reshape(B * H, T, D)
    kf = k.contiguous().reshape(B * H, T, D)
    vf = v.contiguous().reshape(B * H, T, D)
    mc = mask.contiguous()
    if mc.dtype == torch.bool:
        m8 = mc.view(torch.uint8)
    else:
        m8 = mc.to(torch.uint8)
    NB = (T + TB - 1) // TB
    NBP = 1
    while NBP < NB:
        NBP = NBP * 2
    bad = torch.zeros((1,), dtype=torch.int32, device=q.device)
    idx2 = torch.empty((2, NB, NB), dtype=torch.int32, device=q.device)
    cnt2 = torch.empty((2, NB), dtype=torch.int32, device=q.device)
    _prep[(NB * NB + 2 * NB,)](m8, bad, idx2, cnt2, T, NB, TB=TB, NP=NBP, num_warps=4)
    pr, pc, idx, cnt, idxt, cntt = _plan(m8, T, bad)
    o = _BlockAttn.apply(qf, kf, vf, pr, pc, idx, cnt, idxt, cntt, idx2[0], cnt2[0], idx2[1], cnt2[1], bad, NB)
    return o.reshape(B, H, T, D)
