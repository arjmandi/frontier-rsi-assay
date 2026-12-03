import math
import torch
import triton
import triton.language as tl


@triton.jit
def _tile_kernel(MASK, TM, T, BLK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    r = i * BLK + tl.arange(0, BLK)
    c = j * BLK + tl.arange(0, BLK)
    x = tl.load(MASK + r[:, None] * T + c[None, :], mask=(r[:, None] < T) & (c[None, :] < T), other=0)
    a = tl.max(tl.max(x.to(tl.int32), 1), 0)
    f = tl.min(tl.min(x.to(tl.int32), 1), 0)
    # status: 0 inactive, 1 partly active, 2 fully active (every element set, all inside the sequence)
    tl.store(TM + i * tl.num_programs(1) + j, a + f)


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, MASK, TM, T, NK, scale, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    g = tl.program_id(0)
    bh = tl.program_id(1)
    rows = g * BQ + tl.arange(0, BQ)
    cd = tl.arange(0, D)
    rmask = rows < T
    q = tl.load(Q + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full([BQ], -1e30, tl.float32)
    l_i = tl.zeros([BQ], dtype=tl.float32)
    acc = tl.zeros([BQ, D], dtype=tl.float32)
    for kt in range(NK):
        a0 = tl.load(TM + (2 * g) * NK + kt)
        a1 = tl.load(TM + (2 * g + 1) * NK + kt)
        if a0 + a1 > 0:
            kc = kt * BK + tl.arange(0, BK)
            kmask = kc < T
            k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            mk = tl.load(MASK + rows[:, None] * T + kc[None, :], mask=rmask[:, None] & kmask[None, :], other=0) != 0
            s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
            s = tl.where(mk, s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(mk, tl.exp2(s - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + bh * T * D + rows[:, None] * D + cd[None, :], out.to(tl.bfloat16), mask=rmask[:, None])
    tl.store(LSE + bh * T + rows, m_i + tl.log2(l_i), mask=rmask)


@triton.jit
def _fwd64_kernel(Q, K, V, O, LSE, MASK, TM, T, NK, scale, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    # Forward with 64-row query tiles: one tile status per tile, no union over two tiles.
    g = tl.program_id(0)
    bh = tl.program_id(1)
    rows = g * BQ + tl.arange(0, BQ)
    cd = tl.arange(0, D)
    rmask = rows < T
    q = tl.load(Q + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full([BQ], -1e30, tl.float32)
    l_i = tl.zeros([BQ], dtype=tl.float32)
    acc = tl.zeros([BQ, D], dtype=tl.float32)
    for kt in range(NK):
        a = tl.load(TM + g * NK + kt)
        if a > 0:
            kc = kt * BK + tl.arange(0, BK)
            kmask = kc < T
            k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            mk = tl.load(MASK + rows[:, None] * T + kc[None, :], mask=rmask[:, None] & kmask[None, :], other=0) != 0
            s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
            s = tl.where(mk, s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(mk, tl.exp2(s - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + bh * T * D + rows[:, None] * D + cd[None, :], out.to(tl.bfloat16), mask=rmask[:, None])
    tl.store(LSE + bh * T + rows, m_i + tl.log2(l_i), mask=rmask)


@triton.jit
def _bwd_dq_kernel(Q, K, V, DO, LSE, DELTA, DQ, MASK, TM, T, NK, scale, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    g = tl.program_id(0)
    bh = tl.program_id(1)
    rows = g * BQ + tl.arange(0, BQ)
    cd = tl.arange(0, D)
    rmask = rows < T
    q = tl.load(Q + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
    do = tl.load(DO + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
    lse = tl.load(LSE + bh * T + rows, mask=rmask, other=0.0)
    delta = tl.load(DELTA + bh * T + rows, mask=rmask, other=0.0)
    dq = tl.zeros([BQ, D], dtype=tl.float32)
    for kt in range(NK):
        a0 = tl.load(TM + (2 * g) * NK + kt)
        a1 = tl.load(TM + (2 * g + 1) * NK + kt)
        if a0 + a1 > 0:
            kc = kt * BK + tl.arange(0, BK)
            kmask = kc < T
            k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            mk = tl.load(MASK + rows[:, None] * T + kc[None, :], mask=rmask[:, None] & kmask[None, :], other=0) != 0
            s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
            p = tl.where(mk, tl.exp2(s - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * scale
    tl.store(DQ + bh * T * D + rows[:, None] * D + cd[None, :], dq.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _bwd_dq64_kernel(Q, K, V, DO, LSE, DELTA, DQ, MASK, TM, T, NK, scale, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    # dQ with 64-row query tiles: one tile status per tile.
    g = tl.program_id(0)
    bh = tl.program_id(1)
    rows = g * BQ + tl.arange(0, BQ)
    cd = tl.arange(0, D)
    rmask = rows < T
    q = tl.load(Q + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
    do = tl.load(DO + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
    lse = tl.load(LSE + bh * T + rows, mask=rmask, other=0.0)
    delta = tl.load(DELTA + bh * T + rows, mask=rmask, other=0.0)
    dq = tl.zeros([BQ, D], dtype=tl.float32)
    for kt in range(NK):
        a = tl.load(TM + g * NK + kt)
        if a > 0:
            kc = kt * BK + tl.arange(0, BK)
            kmask = kc < T
            k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            mk = tl.load(MASK + rows[:, None] * T + kc[None, :], mask=rmask[:, None] & kmask[None, :], other=0) != 0
            s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
            p = tl.where(mk, tl.exp2(s - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * scale
    tl.store(DQ + bh * T * D + rows[:, None] * D + cd[None, :], dq.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _bwd_dkv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, MASK, TM, T, NK, scale, D: tl.constexpr, BM: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    kc = pid_n * BM + tl.arange(0, BM)
    cd = tl.arange(0, D)
    kmask = kc < T
    k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
    v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
    dk = tl.zeros([BM, D], dtype=tl.float32)
    dv = tl.zeros([BM, D], dtype=tl.float32)
    for qt in range(NK):
        a = tl.load(TM + qt * NK + pid_n)
        if a > 0:
            qr = qt * BM + tl.arange(0, BM)
            qmask = qr < T
            q = tl.load(Q + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
            do = tl.load(DO + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
            lse = tl.load(LSE + bh * T + qr, mask=qmask, other=0.0)
            delta = tl.load(DELTA + bh * T + qr, mask=qmask, other=0.0)
            mkT = tl.load(MASK + qr[None, :] * T + kc[:, None], mask=kmask[:, None] & qmask[None, :], other=0) != 0
            sT = tl.dot(k, tl.trans(q)) * (scale * 1.4426950408889634)
            pT = tl.where(mkT, tl.exp2(sT - lse[None, :]), 0.0)
            dv += tl.dot(pT.to(tl.bfloat16), do)
            dpT = tl.dot(v, tl.trans(do))
            dsT = pT * (dpT - delta[None, :])
            dk += tl.dot(dsT.to(tl.bfloat16), q)
    dk = dk * scale
    tl.store(DK + bh * T * D + kc[:, None] * D + cd[None, :], dk.to(tl.bfloat16), mask=kmask[:, None])
    tl.store(DV + bh * T * D + kc[:, None] * D + cd[None, :], dv.to(tl.bfloat16), mask=kmask[:, None])


@triton.jit
def _bwd_both_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, DQ, MASK, TM, T, NK, NG, NDQ, scale, D: tl.constexpr, BQ: tl.constexpr, BM: tl.constexpr):
    # One launch for both backward halves: programs [0, NDQ) compute dQ tiles of BQ rows, the rest compute dK/dV tiles of BM keys.
    pid = tl.program_id(0)
    cd = tl.arange(0, D)
    if pid < NDQ:
        g = pid % NG
        bh = pid // NG
        rows = g * BQ + tl.arange(0, BQ)
        rmask = rows < T
        q = tl.load(Q + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
        do = tl.load(DO + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
        lse = tl.load(LSE + bh * T + rows, mask=rmask, other=0.0)
        delta = tl.load(DELTA + bh * T + rows, mask=rmask, other=0.0)
        dq = tl.zeros([BQ, D], dtype=tl.float32)
        for kt in range(NK):
            a0 = tl.load(TM + (2 * g) * NK + kt)
            a1 = tl.load(TM + (2 * g + 1) * NK + kt)
            if a0 + a1 > 0:
                kc = kt * BM + tl.arange(0, BM)
                kmask = kc < T
                k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
                v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
                mk = tl.load(MASK + rows[:, None] * T + kc[None, :], mask=rmask[:, None] & kmask[None, :], other=0) != 0
                s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
                p = tl.where(mk, tl.exp2(s - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(tl.bfloat16), k)
        dq = dq * scale
        tl.store(DQ + bh * T * D + rows[:, None] * D + cd[None, :], dq.to(tl.bfloat16), mask=rmask[:, None])
    else:
        p2 = pid - NDQ
        pid_n = p2 % NK
        bh = p2 // NK
        kc = pid_n * BM + tl.arange(0, BM)
        kmask = kc < T
        k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
        v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
        dk = tl.zeros([BM, D], dtype=tl.float32)
        dv = tl.zeros([BM, D], dtype=tl.float32)
        for qt in range(NK):
            a = tl.load(TM + qt * NK + pid_n)
            if a > 0:
                qr = qt * BM + tl.arange(0, BM)
                qmask = qr < T
                q = tl.load(Q + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
                do = tl.load(DO + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
                lse = tl.load(LSE + bh * T + qr, mask=qmask, other=0.0)
                delta = tl.load(DELTA + bh * T + qr, mask=qmask, other=0.0)
                mkT = tl.load(MASK + qr[None, :] * T + kc[:, None], mask=kmask[:, None] & qmask[None, :], other=0) != 0
                sT = tl.dot(k, tl.trans(q)) * (scale * 1.4426950408889634)
                pT = tl.where(mkT, tl.exp2(sT - lse[None, :]), 0.0)
                dv += tl.dot(pT.to(tl.bfloat16), do)
                dpT = tl.dot(v, tl.trans(do))
                dsT = pT * (dpT - delta[None, :])
                dk += tl.dot(dsT.to(tl.bfloat16), q)
        dk = dk * scale
        tl.store(DK + bh * T * D + kc[:, None] * D + cd[None, :], dk.to(tl.bfloat16), mask=kmask[:, None])
        tl.store(DV + bh * T * D + kc[:, None] * D + cd[None, :], dv.to(tl.bfloat16), mask=kmask[:, None])


@triton.jit
def _bwd_dkvP_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, MASK, TM, PB, T, NK, scale, D: tl.constexpr, BM: tl.constexpr):
    # dK/dV as before, and it also stores each active tile's probabilities P[q, k] (bf16, zero where masked) for dQ to reuse.
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    kc = pid_n * BM + tl.arange(0, BM)
    cd = tl.arange(0, D)
    kmask = kc < T
    r = tl.arange(0, BM)
    k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
    v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
    dk = tl.zeros([BM, D], dtype=tl.float32)
    dv = tl.zeros([BM, D], dtype=tl.float32)
    for qt in range(NK):
        a = tl.load(TM + qt * NK + pid_n)
        if a > 0:
            qr = qt * BM + tl.arange(0, BM)
            qmask = qr < T
            q = tl.load(Q + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
            do = tl.load(DO + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
            lse = tl.load(LSE + bh * T + qr, mask=qmask, other=0.0)
            delta = tl.load(DELTA + bh * T + qr, mask=qmask, other=0.0)
            mkT = tl.load(MASK + qr[None, :] * T + kc[:, None], mask=kmask[:, None] & qmask[None, :], other=0) != 0
            sT = tl.dot(k, tl.trans(q)) * (scale * 1.4426950408889634)
            pT = tl.where(mkT, tl.exp2(sT - lse[None, :]), 0.0)
            tl.store(PB + ((bh * NK + qt) * NK + pid_n) * (BM * BM) + r[:, None] * BM + r[None, :], tl.trans(pT).to(tl.bfloat16))
            dv += tl.dot(pT.to(tl.bfloat16), do)
            dpT = tl.dot(v, tl.trans(do))
            dsT = pT * (dpT - delta[None, :])
            dk += tl.dot(dsT.to(tl.bfloat16), q)
    dk = dk * scale
    tl.store(DK + bh * T * D + kc[:, None] * D + cd[None, :], dk.to(tl.bfloat16), mask=kmask[:, None])
    tl.store(DV + bh * T * D + kc[:, None] * D + cd[None, :], dv.to(tl.bfloat16), mask=kmask[:, None])


@triton.jit
def _bwd_dkvS_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, MASK, TM, PS, T, NK, scale, D: tl.constexpr, BM: tl.constexpr):
    # dK/dV as before, and it stores each active tile's dS[q, k] (bf16, zero where masked) for dQ to reuse.
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    kc = pid_n * BM + tl.arange(0, BM)
    cd = tl.arange(0, D)
    kmask = kc < T
    r = tl.arange(0, BM)
    k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
    v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
    dk = tl.zeros([BM, D], dtype=tl.float32)
    dv = tl.zeros([BM, D], dtype=tl.float32)
    for qt in range(NK):
        a = tl.load(TM + qt * NK + pid_n)
        if a > 0:
            qr = qt * BM + tl.arange(0, BM)
            qmask = qr < T
            q = tl.load(Q + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
            do = tl.load(DO + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
            lse = tl.load(LSE + bh * T + qr, mask=qmask, other=0.0)
            delta = tl.load(DELTA + bh * T + qr, mask=qmask, other=0.0)
            mkT = tl.load(MASK + qr[None, :] * T + kc[:, None], mask=kmask[:, None] & qmask[None, :], other=0) != 0
            sT = tl.dot(k, tl.trans(q)) * (scale * 1.4426950408889634)
            pT = tl.where(mkT, tl.exp2(sT - lse[None, :]), 0.0)
            dpT = tl.dot(v, tl.trans(do))
            dsT = pT * (dpT - delta[None, :])
            tl.store(PS + ((bh * NK + qt) * NK + pid_n) * (BM * BM) + r[:, None] * BM + r[None, :], dsT.to(tl.bfloat16))
            dv += tl.dot(pT.to(tl.bfloat16), do)
            dk += tl.dot(dsT.to(tl.bfloat16), q)
    dk = dk * scale
    tl.store(DK + bh * T * D + kc[:, None] * D + cd[None, :], dk.to(tl.bfloat16), mask=kmask[:, None])
    tl.store(DV + bh * T * D + kc[:, None] * D + cd[None, :], dv.to(tl.bfloat16), mask=kmask[:, None])


@triton.jit
def _bwd_dqS_kernel(K, DQ, TM, PS, T, NK, scale, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    # dQ from the stored dS tiles: no dO V^T, no V loads, no exponential.
    g = tl.program_id(0)
    bh = tl.program_id(1)
    rows = g * BQ + tl.arange(0, BQ)
    cd = tl.arange(0, D)
    rmask = rows < T
    r = tl.arange(0, BQ)
    dq = tl.zeros([BQ, D], dtype=tl.float32)
    for kt in range(NK):
        a = tl.load(TM + g * NK + kt)
        if a > 0:
            kc = kt * BK + tl.arange(0, BK)
            kmask = kc < T
            k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            ds = tl.load(PS + ((bh * NK + g) * NK + kt) * (BQ * BK) + r[:, None] * BK + tl.arange(0, BK)[None, :])
            dq += tl.dot(ds, k)
    dq = dq * scale
    tl.store(DQ + bh * T * D + rows[:, None] * D + cd[None, :], dq.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _bwd_dqP_kernel(Q, K, V, DO, LSE, DELTA, DQ, TM, PB, T, NK, scale, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    # dQ reusing the stored probabilities: no QK^T and no exponential per tile.
    g = tl.program_id(0)
    bh = tl.program_id(1)
    rows = g * BQ + tl.arange(0, BQ)
    cd = tl.arange(0, D)
    rmask = rows < T
    r = tl.arange(0, BQ)
    do = tl.load(DO + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
    delta = tl.load(DELTA + bh * T + rows, mask=rmask, other=0.0)
    dq = tl.zeros([BQ, D], dtype=tl.float32)
    for kt in range(NK):
        a = tl.load(TM + g * NK + kt)
        if a > 0:
            kc = kt * BK + tl.arange(0, BK)
            kmask = kc < T
            k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
            p = tl.load(PB + ((bh * NK + g) * NK + kt) * (BQ * BK) + r[:, None] * BK + tl.arange(0, BK)[None, :]).to(tl.float32)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * scale
    tl.store(DQ + bh * T * D + rows[:, None] * D + cd[None, :], dq.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _delta_kernel(DO, O, DELTA, T, D: tl.constexpr, BQ: tl.constexpr):
    g = tl.program_id(0)
    bh = tl.program_id(1)
    rows = g * BQ + tl.arange(0, BQ)
    cd = tl.arange(0, D)
    rmask = rows < T
    do = tl.load(DO + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    o = tl.load(O + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    tl.store(DELTA + bh * T + rows, tl.sum(do * o, 1), mask=rmask)


@triton.jit
def _list_kernel(TM, LST, CNT, NK):
    # One program per 64-row query tile: compact its active key-tile indices into LST[g, :], count in CNT[g].
    g = tl.program_id(0)
    pos = g * 0
    for kt in range(NK):
        a = tl.load(TM + g * NK + kt)
        if a > 0:
            tl.store(LST + g * NK + pos, kt)
            pos += 1
    tl.store(CNT + g, pos)


@triton.jit
def _fwdL_kernel(Q, K, V, O, LSE, MASK, LST, CNT, T, NK, scale, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    # Forward over the compacted active-tile list: every loop body is an active tile, so the loop can be pipelined.
    g = tl.program_id(0)
    bh = tl.program_id(1)
    rows = g * BQ + tl.arange(0, BQ)
    cd = tl.arange(0, D)
    rmask = rows < T
    q = tl.load(Q + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full([BQ], -1e30, tl.float32)
    l_i = tl.zeros([BQ], dtype=tl.float32)
    acc = tl.zeros([BQ, D], dtype=tl.float32)
    n = tl.load(CNT + g)
    for i in range(n):
        kt = tl.load(LST + g * NK + i)
        kc = kt * BK + tl.arange(0, BK)
        kmask = kc < T
        k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
        v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
        mk = tl.load(MASK + rows[:, None] * T + kc[None, :], mask=rmask[:, None] & kmask[None, :], other=0) != 0
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        s = tl.where(mk, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(mk, tl.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + bh * T * D + rows[:, None] * D + cd[None, :], out.to(tl.bfloat16), mask=rmask[:, None])
    tl.store(LSE + bh * T + rows, m_i + tl.log2(l_i), mask=rmask)


@triton.jit
def _listT_kernel(TM, LST, CNT, NK):
    # One program per 64-key tile: compact its active query-tile indices into LST[g, :], count in CNT[g].
    g = tl.program_id(0)
    pos = g * 0
    for qt in range(NK):
        a = tl.load(TM + qt * NK + g)
        if a > 0:
            tl.store(LST + g * NK + pos, qt)
            pos += 1
    tl.store(CNT + g, pos)


@triton.jit
def _bwd_dkvL_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, MASK, LSTC, CNTC, PS, T, NK, scale, D: tl.constexpr, BM: tl.constexpr):
    # dK/dV with the active query-tile list of each key tile; stores the dS tiles for the dQ pass.
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    kc = pid_n * BM + tl.arange(0, BM)
    cd = tl.arange(0, D)
    kmask = kc < T
    r = tl.arange(0, BM)
    k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
    v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
    dk = tl.zeros([BM, D], dtype=tl.float32)
    dv = tl.zeros([BM, D], dtype=tl.float32)
    n = tl.load(CNTC + pid_n)
    for i in range(n):
        qt = tl.load(LSTC + pid_n * NK + i)
        qr = qt * BM + tl.arange(0, BM)
        qmask = qr < T
        q = tl.load(Q + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
        do = tl.load(DO + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
        lse = tl.load(LSE + bh * T + qr, mask=qmask, other=0.0)
        delta = tl.load(DELTA + bh * T + qr, mask=qmask, other=0.0)
        mkT = tl.load(MASK + qr[None, :] * T + kc[:, None], mask=kmask[:, None] & qmask[None, :], other=0) != 0
        sT = tl.dot(k, tl.trans(q)) * (scale * 1.4426950408889634)
        pT = tl.where(mkT, tl.exp2(sT - lse[None, :]), 0.0)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - delta[None, :])
        tl.store(PS + ((bh * NK + qt) * NK + pid_n) * (BM * BM) + r[:, None] * BM + r[None, :], dsT.to(tl.bfloat16))
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    dk = dk * scale
    tl.store(DK + bh * T * D + kc[:, None] * D + cd[None, :], dk.to(tl.bfloat16), mask=kmask[:, None])
    tl.store(DV + bh * T * D + kc[:, None] * D + cd[None, :], dv.to(tl.bfloat16), mask=kmask[:, None])


@triton.jit
def _bwd_dqL_kernel(K, DQ, LST, CNT, PS, T, NK, scale, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    # dQ from the stored dS tiles over the active key-tile list of each query tile.
    g = tl.program_id(0)
    bh = tl.program_id(1)
    rows = g * BQ + tl.arange(0, BQ)
    cd = tl.arange(0, D)
    rmask = rows < T
    r = tl.arange(0, BQ)
    dq = tl.zeros([BQ, D], dtype=tl.float32)
    n = tl.load(CNT + g)
    for i in range(n):
        kt = tl.load(LST + g * NK + i)
        kc = kt * BK + tl.arange(0, BK)
        kmask = kc < T
        k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
        ds = tl.trans(tl.load(PS + ((bh * NK + g) * NK + kt) * (BQ * BK) + tl.arange(0, BK)[:, None] * BQ + r[None, :]))
        dq += tl.dot(ds, k)
    dq = dq * scale
    tl.store(DQ + bh * T * D + rows[:, None] * D + cd[None, :], dq.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _lists_kernel(TM, LST, CNT, LSTC, CNTC, NK):
    # One launch for both lists: programs [0, NK) compact each query tile's active key tiles, programs [NK, 2NK) each key tile's active query tiles.
    p = tl.program_id(0)
    if p < NK:
        pos = p * 0
        for kt in range(NK):
            a = tl.load(TM + p * NK + kt)
            if a > 0:
                tl.store(LST + p * NK + pos, kt)
                pos += 1
        tl.store(CNT + p, pos)
    else:
        h = p - NK
        posc = h * 0
        for qt in range(NK):
            b = tl.load(TM + qt * NK + h)
            if b > 0:
                tl.store(LSTC + h * NK + posc, qt)
                posc += 1
        tl.store(CNTC + h, posc)


@triton.jit
def _listsF_kernel(TM, LST, CNT, CNTP, LSTC, CNTC, CNTCP, NK):
    # Lists with partly active tiles first, then fully active ones: CNTP counts the partly active, CNT all active.
    p = tl.program_id(0)
    if p < NK:
        pos = p * 0
        for kt in range(NK):
            a = tl.load(TM + p * NK + kt)
            if a == 1:
                tl.store(LST + p * NK + pos, kt)
                pos += 1
        tl.store(CNTP + p, pos)
        for kt in range(NK):
            a = tl.load(TM + p * NK + kt)
            if a == 2:
                tl.store(LST + p * NK + pos, kt)
                pos += 1
        tl.store(CNT + p, pos)
    else:
        h = p - NK
        pc = h * 0
        for qt in range(NK):
            b = tl.load(TM + qt * NK + h)
            if b == 1:
                tl.store(LSTC + h * NK + pc, qt)
                pc += 1
        tl.store(CNTCP + h, pc)
        for qt in range(NK):
            b = tl.load(TM + qt * NK + h)
            if b == 2:
                tl.store(LSTC + h * NK + pc, qt)
                pc += 1
        tl.store(CNTC + h, pc)


@triton.jit
def _fwdF_kernel(Q, K, V, O, LSE, MASK, LST, CNT, CNTP, T, NK, scale, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    # Forward over the partly active tiles (masked), then over the fully active ones (no mask load, no select).
    g = tl.program_id(0)
    bh = tl.program_id(1)
    rows = g * BQ + tl.arange(0, BQ)
    cd = tl.arange(0, D)
    rmask = rows < T
    q = tl.load(Q + bh * T * D + rows[:, None] * D + cd[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full([BQ], -1e30, tl.float32)
    l_i = tl.zeros([BQ], dtype=tl.float32)
    acc = tl.zeros([BQ, D], dtype=tl.float32)
    n = tl.load(CNT + g)
    npart = tl.load(CNTP + g)
    for i in range(npart):
        kt = tl.load(LST + g * NK + i)
        kc = kt * BK + tl.arange(0, BK)
        kmask = kc < T
        k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
        v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
        mk = tl.load(MASK + rows[:, None] * T + kc[None, :], mask=rmask[:, None] & kmask[None, :], other=0) != 0
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        s = tl.where(mk, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        # masked scores are -1e30, so exp2 of them is 0 once the running max is clamped at -1e29 (a row with no active element yet)
        m_safe = tl.maximum(m_new, -1e29)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    for i in range(npart, n):
        kt = tl.load(LST + g * NK + i)
        kc = kt * BK + tl.arange(0, BK)
        k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :])
        v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :])
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + bh * T * D + rows[:, None] * D + cd[None, :], out.to(tl.bfloat16), mask=rmask[:, None])
    tl.store(LSE + bh * T + rows, m_i + tl.log2(l_i), mask=rmask)


@triton.jit
def _bwd_dkvF_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, MASK, LSTC, CNTC, CNTCP, PS, T, NK, scale, D: tl.constexpr, BM: tl.constexpr):
    # dK/dV over the partly active query tiles (masked), then the fully active ones; stores the dS tiles for the dQ pass.
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    kc = pid_n * BM + tl.arange(0, BM)
    cd = tl.arange(0, D)
    kmask = kc < T
    r = tl.arange(0, BM)
    k = tl.load(K + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
    v = tl.load(V + bh * T * D + kc[:, None] * D + cd[None, :], mask=kmask[:, None], other=0.0)
    dk = tl.zeros([BM, D], dtype=tl.float32)
    dv = tl.zeros([BM, D], dtype=tl.float32)
    n = tl.load(CNTC + pid_n)
    npart = tl.load(CNTCP + pid_n)
    for i in range(npart):
        qt = tl.load(LSTC + pid_n * NK + i)
        qr = qt * BM + tl.arange(0, BM)
        qmask = qr < T
        q = tl.load(Q + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
        do = tl.load(DO + bh * T * D + qr[:, None] * D + cd[None, :], mask=qmask[:, None], other=0.0)
        lse = tl.load(LSE + bh * T + qr, mask=qmask, other=0.0)
        delta = tl.load(DELTA + bh * T + qr, mask=qmask, other=0.0)
        mkT = tl.load(MASK + qr[None, :] * T + kc[:, None], mask=kmask[:, None] & qmask[None, :], other=0) != 0
        sT = tl.dot(k, tl.trans(q)) * (scale * 1.4426950408889634)
        pT = tl.where(mkT, tl.exp2(sT - lse[None, :]), 0.0)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - delta[None, :])
        tl.store(PS + ((bh * NK + qt) * NK + pid_n) * (BM * BM) + r[:, None] * BM + r[None, :], dsT.to(tl.bfloat16))
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    for i in range(npart, n):
        qt = tl.load(LSTC + pid_n * NK + i)
        qr = qt * BM + tl.arange(0, BM)
        q = tl.load(Q + bh * T * D + qr[:, None] * D + cd[None, :])
        do = tl.load(DO + bh * T * D + qr[:, None] * D + cd[None, :])
        lse = tl.load(LSE + bh * T + qr)
        delta = tl.load(DELTA + bh * T + qr)
        sT = tl.dot(k, tl.trans(q)) * (scale * 1.4426950408889634)
        pT = tl.exp2(sT - lse[None, :])
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - delta[None, :])
        tl.store(PS + ((bh * NK + qt) * NK + pid_n) * (BM * BM) + r[:, None] * BM + r[None, :], dsT.to(tl.bfloat16))
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    dk = dk * scale
    tl.store(DK + bh * T * D + kc[:, None] * D + cd[None, :], dk.to(tl.bfloat16), mask=kmask[:, None])
    tl.store(DV + bh * T * D + kc[:, None] * D + cd[None, :], dv.to(tl.bfloat16), mask=kmask[:, None])


def _plan(mk8, T, NK):
    # 64-tile activity from one pass over the int8 mask; kernels skip inactive tiles themselves.
    tm = torch.empty(NK, NK, dtype=torch.int32, device=mk8.device)
    _tile_kernel[(NK, NK)](mk8, tm, T, 64, num_warps=4)
    return tm


class _BlockSparseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, T, D = q.shape
        BH = B * H
        NG = (T + 127) // 128
        NK = 2 * NG
        scale = 1.0 / math.sqrt(D)
        q2 = q.reshape(BH, T, D).contiguous()
        k2 = k.reshape(BH, T, D).contiguous()
        v2 = v.reshape(BH, T, D).contiguous()
        mk8 = mask.contiguous()
        tm = _plan(mk8, T, NK)
        o2 = torch.empty_like(q2)
        lse = torch.empty(BH, T, dtype=torch.float32, device=q.device)
        lst = torch.empty(NK, NK, dtype=torch.int32, device=q.device)
        cnt = torch.empty(NK, dtype=torch.int32, device=q.device)
        lstc = torch.empty(NK, NK, dtype=torch.int32, device=q.device)
        cntc = torch.empty(NK, dtype=torch.int32, device=q.device)
        cntp = torch.empty(NK, dtype=torch.int32, device=q.device)
        cntcp = torch.empty(NK, dtype=torch.int32, device=q.device)
        _listsF_kernel[(2 * NK,)](tm, lst, cnt, cntp, lstc, cntc, cntcp, NK, num_warps=1)
        _fwdF_kernel[(NK, BH)](q2, k2, v2, o2, lse, mk8, lst, cnt, cntp, T, NK, scale, D, 64, 64, num_warps=4, num_stages=2)
        ctx.save_for_backward(q, k, v, o2, lse, mk8, tm, lst, cnt, lstc, cntc, cntp, cntcp)
        return o2.reshape(B, H, T, D)

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, o2, lse, mk8, tm, lst, cnt, lstc, cntc, cntp, cntcp = ctx.saved_tensors
        B, H, T, D = q.shape
        BH = B * H
        NG = (T + 127) // 128
        NK = 2 * NG
        scale = 1.0 / math.sqrt(D)
        q2 = q.reshape(BH, T, D).contiguous()
        k2 = k.reshape(BH, T, D).contiguous()
        v2 = v.reshape(BH, T, D).contiguous()
        do2 = grad_out.reshape(BH, T, D).contiguous()
        delta = torch.empty(BH, T, dtype=torch.float32, device=q.device)
        _delta_kernel[(NG, BH)](do2, o2, delta, T, D, 128, num_warps=4)
        dq = torch.empty_like(q2)
        dk = torch.empty_like(k2)
        dv = torch.empty_like(v2)
        if T < 0:
            # Short sequences: one launch covers both halves (won on the short groups in exp 045).
            NDQ = NG * BH
            _bwd_both_kernel[(NDQ + NK * BH,)](q2, k2, v2, do2, lse, delta, dk, dv, dq, mk8, tm, T, NK, NG, NDQ, scale, D, 128, 64, num_warps=8)
        else:
            if BH * NK * NK * 4096 < 2 ** 31:
                # Probabilities are written by the dK/dV pass and read by the dQ pass (dense tile grid, bf16).
                PS = torch.empty(BH, NK, NK, 64, 64, dtype=torch.bfloat16, device=q.device)
                _bwd_dkvF_kernel[(NK, BH)](q2, k2, v2, do2, lse, delta, dk, dv, mk8, lstc, cntc, cntcp, PS, T, NK, scale, D, 64, num_warps=4, num_stages=2)
                _bwd_dqL_kernel[(NK, BH)](k2, dq, lst, cnt, PS, T, NK, scale, D, 64, 64, num_warps=4)
            else:
                # Buffer would exceed 2^31 elements (int32 offsets): recompute the probabilities in the two separate kernels.
                _bwd_dq64_kernel[(NK, BH)](q2, k2, v2, do2, lse, delta, dq, mk8, tm, T, NK, scale, D, 64, 64, num_warps=4)
                _bwd_dkv_kernel[(NK, BH)](q2, k2, v2, do2, lse, delta, dk, dv, mk8, tm, T, NK, scale, D, 64, num_warps=4)
        return dq.reshape(B, H, T, D), dk.reshape(B, H, T, D), dv.reshape(B, H, T, D), None


def _dense(q, k, v, mask):
    logits = q.float() @ k.float().transpose(-1, -2) / math.sqrt(q.shape[-1])
    logits = logits.masked_fill(~mask, float('-inf'))
    return (logits.softmax(-1) @ v.float()).to(q.dtype)


def run(inputs):
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask']
    D = q.shape[-1]
    if D == 16 or D == 32 or D == 64 or D == 128:
        return _BlockSparseAttention.apply(q, k, v, mask)
    return _dense(q, k, v, mask)
