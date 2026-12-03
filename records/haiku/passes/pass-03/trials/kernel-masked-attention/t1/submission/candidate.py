import torch
import triton
import triton.language as tl
from torch.nn import functional as F

CFG_BM = 64
CFG_BN = 64
CFG_NW_S = 4
CFG_NW_L = 4
LOG2E = 1.4426950408889634


@triton.jit
def _count_kernel(M, OUT, MT, L, NK, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # One program per row of tiles: the corner element of every 64x64 tile in the row, loaded as one vector.
    pm = tl.program_id(0)
    pn = tl.arange(0, BK)
    m = tl.load(M + (pm * BM) * L + pn * BN, mask=pn < NK, other=0)
    tl.store(OUT + pm * NK + pn, (m != 0).to(tl.int32), mask=pn < NK)


@triton.jit
def _delta_kernel(DO, O, DELTA, L, BM: tl.constexpr, D: tl.constexpr):
    pm = tl.program_id(0)
    bh = tl.program_id(1)
    rows = pm * BM + tl.arange(0, BM)
    rmask = rows < L
    dd = tl.arange(0, D)
    base = bh * L * D
    do = tl.load(DO + base + rows[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    o = tl.load(O + base + rows[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    tl.store(DELTA + bh * L + rows, tl.sum(do * o, 1), mask=rmask)


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, M, LUT, CNT, L, NK, scale, sl2, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pm = tl.program_id(0)
    bh = tl.program_id(1)
    rows = pm * BM + tl.arange(0, BM)
    rmask = rows < L
    dd = tl.arange(0, D)
    lr = tl.arange(0, BM)
    bn = tl.arange(0, BN)
    base = bh * L * D
    q = tl.load(Q + base + rows[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(CNT + pm)
    for j in range(0, cnt):
        c = tl.load(LUT + pm * NK + j)
        cols = c * BN + bn
        cmask = cols < L
        k = tl.load(K + base + cols[:, None] * D + dd[None, :], mask=cmask[:, None], other=0.0)
        v = tl.load(V + base + cols[:, None] * D + dd[None, :], mask=cmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * sl2
        s = tl.where(cmask[None, :], s, -2e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + base + rows[:, None] * D + dd[None, :], out.to(tl.bfloat16), mask=rmask[:, None])
    tl.store(LSE + bh * L + rows, m_i + tl.log2(l_i), mask=rmask)


@triton.jit
def _bwd_dkdv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, M, LUTC, CNTC, L, NK, NQ, scale, sl2, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pc = tl.program_id(0)
    bh = tl.program_id(1)
    cols = pc * BN + tl.arange(0, BN)
    cmask = cols < L
    dd = tl.arange(0, D)
    lr = tl.arange(0, BM)
    bn = tl.arange(0, BN)
    base = bh * L * D
    k = tl.load(K + base + cols[:, None] * D + dd[None, :], mask=cmask[:, None], other=0.0)
    v = tl.load(V + base + cols[:, None] * D + dd[None, :], mask=cmask[:, None], other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    cnt = tl.load(CNTC + pc)
    for j in range(0, cnt):
        r = tl.load(LUTC + pc * NQ + j)
        rows = r * BM + lr
        rmask = rows < L
        q = tl.load(Q + base + rows[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0)
        do = tl.load(DO + base + rows[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0)
        lse = tl.load(LSE + bh * L + rows, mask=rmask, other=0.0)
        delta = tl.load(DELTA + bh * L + rows, mask=rmask, other=0.0)
        mt = tl.load(M + (r * NK + pc) * (BM * BN) + lr[:, None] * BN + bn[None, :])
        valid = mt != 0
        s = tl.dot(q, tl.trans(k)) * sl2
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    dk = dk * scale
    tl.store(DK + base + cols[:, None] * D + dd[None, :], dk.to(tl.bfloat16), mask=cmask[:, None])
    tl.store(DV + base + cols[:, None] * D + dd[None, :], dv.to(tl.bfloat16), mask=cmask[:, None])


@triton.jit
def _bwd_dq_kernel(Q, K, V, DO, O, LSE, DELTA, DQ, M, LUT, CNT, L, NK, scale, sl2, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pm = tl.program_id(0)
    bh = tl.program_id(1)
    rows = pm * BM + tl.arange(0, BM)
    rmask = rows < L
    dd = tl.arange(0, D)
    lr = tl.arange(0, BM)
    bn = tl.arange(0, BN)
    base = bh * L * D
    q = tl.load(Q + base + rows[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0)
    do = tl.load(DO + base + rows[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0)
    lse = tl.load(LSE + bh * L + rows, mask=rmask, other=0.0)
    o = tl.load(O + base + rows[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(do.to(tl.float32) * o, 1)
    tl.store(DELTA + bh * L + rows, delta, mask=rmask)
    dq = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(CNT + pm)
    c = tl.load(LUT + pm * NK)
    cols = c * BN + bn
    cmask = cols < L
    k = tl.load(K + base + cols[:, None] * D + dd[None, :], mask=cmask[:, None], other=0.0)
    v = tl.load(V + base + cols[:, None] * D + dd[None, :], mask=cmask[:, None], other=0.0)
    mt = tl.load(M + (pm * NK + c) * (BM * BN) + lr[:, None] * BN + bn[None, :])
    for j in range(0, cnt):
        valid = mt != 0
        s = tl.dot(q, tl.trans(k)) * sl2
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
        jn = tl.minimum(j + 1, cnt - 1)
        cn = tl.load(LUT + pm * NK + jn)
        cols = cn * BN + bn
        cmask = cols < L
        k = tl.load(K + base + cols[:, None] * D + dd[None, :], mask=cmask[:, None], other=0.0)
        v = tl.load(V + base + cols[:, None] * D + dd[None, :], mask=cmask[:, None], other=0.0)
        mt = tl.load(M + (pm * NK + cn) * (BM * BN) + lr[:, None] * BN + bn[None, :])
    dq = dq * scale
    tl.store(DQ + base + rows[:, None] * D + dd[None, :], dq.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _lut_kernel(CNTT, LUT, CNT, NC, SI, SC):
    # Row i of a lookup table: the active column indices in increasing order, and their count.
    i = tl.program_id(0)
    n = 0
    for c in range(0, NC):
        a = tl.load(CNTT + i * SI + c * SC) > 0
        tl.store(LUT + i * NC + n, c, mask=a)
        n = n + a.to(tl.int32)
    tl.store(CNT + i, n)


@triton.jit
def _lut2_kernel(CNTT, LUT, CNT, LUTC, CNTC, NQ, NK, BK: tl.constexpr, BQ: tl.constexpr):
    # Both lookup tables in one launch: programs 0..NQ-1 build the rows, the rest the columns.
    # Each row or column is loaded as one vector and compacted with a prefix sum.
    i = tl.program_id(0)
    if i < NQ:
        cc = tl.arange(0, BK)
        a0 = (tl.load(CNTT + i * NK + cc, mask=cc < NK, other=0) > 0).to(tl.int32)
        pos0 = tl.cumsum(a0, 0) - 1
        tl.store(LUT + i * NK + pos0, cc, mask=a0 > 0)
        tl.store(CNT + i, tl.sum(a0, 0))
    else:
        jj = i - NQ
        rr = tl.arange(0, BQ)
        a1 = (tl.load(CNTT + rr * NK + jj, mask=rr < NQ, other=0) > 0).to(tl.int32)
        pos1 = tl.cumsum(a1, 0) - 1
        tl.store(LUTC + jj * NQ + pos1, rr, mask=a1 > 0)
        tl.store(CNTC + jj, tl.sum(a1, 0))


def _layout(mask, L):
    NQ = (L + CFG_BM - 1) // CFG_BM
    NK = (L + CFG_BN - 1) // CFG_BN
    m8 = mask.contiguous().view(torch.int8)
    cntt = torch.empty((NQ, NK), dtype=torch.int32, device=mask.device)
    mt = torch.empty((NQ * NK * CFG_BM * CFG_BN,), dtype=torch.int8, device=mask.device)
    _count_kernel[(NQ,)](m8, cntt, mt, L, NK, BM=CFG_BM, BN=CFG_BN, BK=triton.next_power_of_2(NK), num_warps=1)
    lut = torch.empty((NQ, NK), dtype=torch.int32, device=mask.device)
    cnt = torch.empty((NQ,), dtype=torch.int32, device=mask.device)
    lutc = torch.empty((NK, NQ), dtype=torch.int32, device=mask.device)
    cntc = torch.empty((NK,), dtype=torch.int32, device=mask.device)
    _lut2_kernel[(NQ + NK,)](cntt, lut, cnt, lutc, cntc, NQ, NK, BK=triton.next_power_of_2(NK), BQ=triton.next_power_of_2(NQ), num_warps=1)
    return mt, lut, cnt, lutc, cntc


class _BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mt, lut, cnt, lutc, cntc):
        B, H, L, D = q.shape
        NQ = lut.shape[0]
        NK = lut.shape[1]
        o = torch.empty_like(q)
        lse = torch.empty((B * H, L), dtype=torch.float32, device=q.device)
        nw = CFG_NW_S if D <= 64 else CFG_NW_L
        _fwd_kernel[(NQ, B * H)](q, k, v, o, lse, mt, lut, cnt, L, NK, D ** -0.5, D ** -0.5 * LOG2E, BM=CFG_BM, BN=CFG_BN, D=D, num_warps=nw, num_stages=2)
        ctx.save_for_backward(q, k, v, o, lse, mt, lut, cnt, lutc, cntc)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, mt, lut, cnt, lutc, cntc = ctx.saved_tensors
        B, H, L, D = q.shape
        NQ = lut.shape[0]
        NK = lut.shape[1]
        do = do.contiguous()
        delta = torch.empty((B * H, L), dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        nw = CFG_NW_S if D <= 64 else CFG_NW_L
        # dQ first: it computes delta for its own rows (dO . O) and stores it for the dK/dV launch that follows.
        _bwd_dq_kernel[(NQ, B * H)](q, k, v, do, o, lse, delta, dq, mt, lut, cnt, L, NK, D ** -0.5, D ** -0.5 * LOG2E, BM=CFG_BM, BN=CFG_BN, D=D, num_warps=nw)
        _bwd_dkdv_kernel[(NK, B * H)](q, k, v, do, lse, delta, dk, dv, mt, lutc, cntc, L, NK, NQ, D ** -0.5, D ** -0.5 * LOG2E, BM=CFG_BM, BN=CFG_BN, D=D, num_warps=nw, num_stages=2)
        return dq, dk, dv, None, None, None, None, None


def run(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask']
    L = q.shape[-2]
    D = q.shape[-1]
    if mask.dim() != 2 or D not in (16, 32, 64, 128):
        if mask.dim() == 2:
            mask = mask[None, None]
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    mt, lut, cnt, lutc, cntc = _layout(mask, L)
    return _BlockAttn.apply(q, k, v, mt, lut, cnt, lutc, cntc)
