import math

import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(Q, K, V, O, L, M, OCC, T, NP, NKT, NKS, scale, D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    bh = tl.program_id(1)
    rows = pm * BM + tl.arange(0, BM)
    dd = tl.arange(0, DP)
    dmask = dd < D
    qm = (rows[:, None] < T) & dmask[None, :]
    base = bh * T * D
    q = tl.load(Q + base + rows[:, None] * D + dd[None, :], qm, 0.0)
    m_i = tl.full((BM,), -1e30, tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DP), tl.float32)
    for j in range(NKT):
        if tl.load(OCC + pm * NKS + j) != 0:
            cols = j * BN + tl.arange(0, BN)
            km = (cols[:, None] < T) & dmask[None, :]
            k = tl.load(K + base + cols[:, None] * D + dd[None, :], km, 0.0)
            v = tl.load(V + base + cols[:, None] * D + dd[None, :], km, 0.0)
            mt = tl.load(M + rows[:, None] * NP + cols[None, :]) != 0
            s = tl.dot(q, tl.trans((k.to(tl.float32) * scale).to(tl.bfloat16)))
            s = tl.where(mt, s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.where(mt, tl.exp2((s - m_new[:, None]) * 1.4426950408889634), 0.0)
            alpha = tl.exp2((m_i - m_new) * 1.4426950408889634)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    o = acc / l_safe[:, None]
    tl.store(O + base + rows[:, None] * D + dd[None, :], o.to(tl.bfloat16), qm)
    lse = m_i + tl.log(l_safe)
    tl.store(L + bh * T + rows, lse, rows < T)


@triton.jit
def _bwd_dkdv_kernel(Q, K, V, DO, L, DL, M, OCC, OCCT, DS, DK, DV, T, NP, NQT, NKT, NKS, scale, D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pk = tl.program_id(0)
    bh = tl.program_id(1)
    cols = pk * BN + tl.arange(0, BN)
    dd = tl.arange(0, DP)
    dmask = dd < D
    base = bh * T * D
    km = (cols[:, None] < T) & dmask[None, :]
    k = tl.load(K + base + cols[:, None] * D + dd[None, :], km, 0.0)
    v = tl.load(V + base + cols[:, None] * D + dd[None, :], km, 0.0)
    dk = tl.zeros((BN, DP), tl.float32)
    dv = tl.zeros((BN, DP), tl.float32)
    rl = tl.arange(0, BM)
    cl = tl.arange(0, BN)
    for i in range(NQT):
        if tl.load(OCCT + pk * (NP // BM) + i) != 0:
            rows = i * BM + rl
            qm = (rows[:, None] < T) & dmask[None, :]
            q = tl.load(Q + base + rows[:, None] * D + dd[None, :], qm, 0.0)
            do = tl.load(DO + base + rows[:, None] * D + dd[None, :], qm, 0.0)
            lse = tl.load(L + bh * T + rows, rows < T, 0.0)
            dl = tl.load(DL + bh * T + rows, rows < T, 0.0)
            mt = tl.load(M + rows[:, None] * NP + cols[None, :]) != 0
            s = tl.dot(q, tl.trans(k)) * scale
            p = tl.where(mt, tl.exp2((s - lse[:, None]) * 1.4426950408889634), 0.0)
            dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
            dp = tl.dot(do, tl.trans(v))
            ds = (p * (dp - dl[:, None])).to(tl.bfloat16)
            tile = ((bh * NQT + i) * NKT + pk).to(tl.int64)
            tl.store(DS + tile * (BM * BN) + rl[:, None] * BN + cl[None, :], ds)
            dk += tl.dot(tl.trans(ds), q)
    dk = dk * tl.exp(tl.log(scale))
    tl.store(DK + base + cols[:, None] * D + dd[None, :], dk.to(tl.bfloat16), km)
    tl.store(DV + base + cols[:, None] * D + dd[None, :], dv.to(tl.bfloat16), km)


@triton.jit
def _bwd_dq_kernel(K, DS, OCC, DQ, T, NQT, NKT, NKS, scale, D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    bh = tl.program_id(1)
    rows = pm * BM + tl.arange(0, BM)
    dd = tl.arange(0, DP)
    dmask = dd < D
    base = bh * T * D
    rl = tl.arange(0, BM)
    cl = tl.arange(0, BN)
    dq = tl.zeros((BM, DP), tl.float32)
    for j in range(NKT):
        if tl.load(OCC + pm * NKS + j) != 0:
            cols = j * BN + cl
            km = (cols[:, None] < T) & dmask[None, :]
            k = tl.load(K + base + cols[:, None] * D + dd[None, :], km, 0.0)
            tile = ((bh * NQT + pm) * NKT + j).to(tl.int64)
            ds = tl.load(DS + tile * (BM * BN) + rl[:, None] * BN + cl[None, :])
            dq += tl.dot(ds, k)
    dq = dq * scale
    qm = (rows[:, None] < T) & dmask[None, :]
    tl.store(DQ + base + rows[:, None] * D + dd[None, :], dq.to(tl.bfloat16), qm)


@triton.jit
def _delta_kernel(DO, O, DL, T, D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr):
    pm = tl.program_id(0)
    bh = tl.program_id(1)
    rows = pm * BM + tl.arange(0, BM)
    dd = tl.arange(0, DP)
    m = (rows[:, None] < T) & (dd[None, :] < D)
    off = bh * T * D + rows[:, None] * D + dd[None, :]
    a = tl.load(DO + off, m, 0.0).to(tl.float32)
    b = tl.load(O + off, m, 0.0).to(tl.float32)
    tl.store(DL + bh * T + rows, tl.sum(a * b, 1), rows < T)


# Tile and warp settings. The mask is padded to a multiple of PAD, so any tile up to PAD divides it.
PAD = 128
BM = 64
BN = 64
WF = 4
WB = 4
NS = 3


@triton.jit
def _occ_kernel(M, OCC, OCCT, NP, NKS, NQS, BM: tl.constexpr, BN: tl.constexpr):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    r = pi * BM + tl.arange(0, BM)
    c = pj * BN + tl.arange(0, BN)
    t = tl.load(M + r[:, None] * NP + c[None, :]).to(tl.int32)
    v = tl.max(tl.max(t, 1), 0)
    tl.store(OCC + pi * NKS + pj, v.to(tl.int8))
    tl.store(OCCT + pj * NQS + pi, v.to(tl.int8))


def _occupancy(mp, bm, bn):
    NP = mp.shape[0]
    occ = torch.empty((NP // bm, NP // bn), dtype=torch.int8, device=mp.device)
    occt = torch.empty((NP // bn, NP // bm), dtype=torch.int8, device=mp.device)
    _occ_kernel[(NP // bm, NP // bn)](mp.view(torch.int8), occ, occt, NP, NP // bn, NP // bm, BM=bm, BN=bn)
    return occ, occt


class _BlockAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, T, D = q.shape
        BH = B * H
        DP = triton.next_power_of_2(D)
        if T % BM == 0 and T % BN == 0:
            mp = mask.contiguous()
        else:
            NP0 = triton.cdiv(T, PAD) * PAD
            mp = torch.zeros((NP0, NP0), dtype=torch.bool, device=q.device)
            mp[:T, :T] = mask
        NP = mp.shape[0]
        occ, occt = _occupancy(mp, BM, BN)
        M8 = mp.view(torch.int8)
        q2 = q.reshape(BH, T, D)
        k2 = k.reshape(BH, T, D)
        v2 = v.reshape(BH, T, D)
        o = torch.empty((BH, T, D), dtype=q.dtype, device=q.device)
        lse = torch.empty((BH, T), dtype=torch.float32, device=q.device)
        scale = 1.0 / math.sqrt(D)
        _fwd_kernel[(triton.cdiv(T, BM), BH)](q2, k2, v2, o, lse, M8, occ, T, NP, triton.cdiv(T, BN), NP // BN, scale, D=D, DP=DP, BM=BM, BN=BN, num_warps=WF, num_stages=NS)
        ctx.save_for_backward(q, k, v, o, lse, M8, occ, occt)
        return o.reshape(q.shape)

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, o, lse, M8, occ, occt = ctx.saved_tensors
        B, H, T, D = q.shape
        BH = B * H
        DP = triton.next_power_of_2(D)
        NP = M8.shape[0]
        NQT = triton.cdiv(T, BM)
        NKT = triton.cdiv(T, BN)
        q2 = q.reshape(BH, T, D)
        k2 = k.reshape(BH, T, D)
        v2 = v.reshape(BH, T, D)
        do2 = grad_out.contiguous().reshape(BH, T, D)
        dl = torch.empty((BH, T), dtype=torch.float32, device=q.device)
        _delta_kernel[(triton.cdiv(T, BM), BH)](do2, o, dl, T, D=D, DP=DP, BM=BM, num_warps=WB)
        ds = torch.empty((BH * NQT * NKT * BM * BN,), dtype=torch.bfloat16, device=q.device)
        dk = torch.empty((BH, T, D), dtype=q.dtype, device=q.device)
        dv = torch.empty((BH, T, D), dtype=q.dtype, device=q.device)
        dq = torch.empty((BH, T, D), dtype=q.dtype, device=q.device)
        scale = 1.0 / math.sqrt(D)
        _bwd_dkdv_kernel[(NKT, BH)](q2, k2, v2, do2, lse, dl, M8, occ, occt, ds, dk, dv, T, NP, NQT, NKT, NP // BN, scale, D=D, DP=DP, BM=BM, BN=BN, num_warps=WB, num_stages=NS)
        _bwd_dq_kernel[(NQT, BH)](k2, ds, occ, dq, T, NQT, NKT, NP // BN, scale, D=D, DP=DP, BM=BM, BN=BN, num_warps=WB, num_stages=NS)
        return dq.reshape(q.shape), dk.reshape(k.shape), dv.reshape(v.shape), None


def run(inputs):
    return _BlockAttention.apply(inputs['q'], inputs['k'], inputs['v'], inputs['mask'])
