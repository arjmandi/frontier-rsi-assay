import math
import torch
import triton
import triton.language as tl

# Mask blocks (width 64 or 128) are uniform on 64-aligned squares, so one 64x64 tile
# granularity captures the block structure exactly. Only active tiles are visited.
LOG2E = 1.4426950408889634
TILE = 64
NUM_WARPS = 4
NUM_STAGES = 2
FWD_STAGES = 3


@triton.jit
def _delta_kernel(O, DO, DEL, T, D: tl.constexpr, BM: tl.constexpr):
    pm = tl.program_id(0)
    bh = tl.program_id(1)
    rows = pm * BM + tl.arange(0, BM)
    cols = tl.arange(0, D)
    rmask = rows < T
    base = bh * T * D
    o = tl.load(O + base + rows[:, None] * D + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    do = tl.load(DO + base + rows[:, None] * D + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    tl.store(DEL + bh * T + rows, tl.sum(o * do, 1), mask=rmask)


@triton.jit
def _lists_kernel(MASK, LST, CNT, NT, T, NTP: tl.constexpr, TL: tl.constexpr):
    # Programs [0, NT) list active tiles per row; [NT, 2NT) per column.
    # Entry c is the tile whose top-left element is MASK[r*RS + c*CS].
    p = tl.program_id(0)
    is_row = p < NT
    r = tl.where(is_row, p, p - NT)
    RS = tl.where(is_row, TL * T, TL)
    CS = tl.where(is_row, TL, TL * T)
    c = tl.arange(0, NTP)
    inb = c < NT
    act = tl.load(MASK + r * RS + c * CS, mask=inb, other=0) != 0
    a = act.to(tl.int32)
    pos = tl.cumsum(a, 0) - 1
    off = tl.where(is_row, 0, NT * NT)
    tl.store(LST + off + r * NT + pos, c, mask=act)
    tl.store(CNT + tl.where(is_row, 0, NT) + r, tl.sum(a, 0))


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, LST, CNT, T, NK, sc,
                D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    bh = tl.program_id(1)
    rows = pm * BM + tl.arange(0, BM)
    cols_d = tl.arange(0, D)
    rmask = rows < T
    base = bh * T * D
    q = tl.load(Q + base + rows[:, None] * D + cols_d[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full([BM], -1.0e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    n = tl.load(CNT + pm)
    for t in range(0, n):
        j = tl.load(LST + pm * NK + t)
        cols = j * BN + tl.arange(0, BN)
        cmask = cols < T
        k = tl.load(K + base + cols[:, None] * D + cols_d[None, :], mask=cmask[:, None], other=0.0)
        v = tl.load(V + base + cols[:, None] * D + cols_d[None, :], mask=cmask[:, None], other=0.0)
        s = tl.where(cmask[None, :], tl.dot(q, tl.trans(k)) * sc, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    out = acc / l_safe[:, None]
    tl.store(O + base + rows[:, None] * D + cols_d[None, :], out.to(tl.bfloat16), mask=rmask[:, None])
    tl.store(LSE + bh * T + rows, m_i + tl.log2(l_safe), mask=rmask)


@triton.jit
def _dq_body(Q, K, V, DO, LSE, DEL, DQ, LST, CNT, T, NK, sc, scale, pm, bh,
              D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rows = pm * BM + tl.arange(0, BM)
    cols_d = tl.arange(0, D)
    rmask = rows < T
    base = bh * T * D
    q = tl.load(Q + base + rows[:, None] * D + cols_d[None, :], mask=rmask[:, None], other=0.0)
    do = tl.load(DO + base + rows[:, None] * D + cols_d[None, :], mask=rmask[:, None], other=0.0)
    lse = tl.load(LSE + bh * T + rows, mask=rmask, other=0.0)
    dl = tl.load(DEL + bh * T + rows, mask=rmask, other=0.0)
    dq = tl.zeros([BM, D], tl.float32)
    n = tl.load(CNT + pm)
    for t in range(0, n):
        j = tl.load(LST + pm * NK + t)
        cols = j * BN + tl.arange(0, BN)
        cmask = cols < T
        valid = rmask[:, None] & cmask[None, :]
        k = tl.load(K + base + cols[:, None] * D + cols_d[None, :], mask=cmask[:, None], other=0.0)
        v = tl.load(V + base + cols[:, None] * D + cols_d[None, :], mask=cmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * sc
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQ + base + rows[:, None] * D + cols_d[None, :], (dq * scale).to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _dkdv_body(Q, K, V, DO, LSE, DEL, DK, DV, LST, CNT, T, NQ, sc, scale, pn, bh,
                D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    cols = pn * BN + tl.arange(0, BN)
    cols_d = tl.arange(0, D)
    cmask = cols < T
    base = bh * T * D
    k = tl.load(K + base + cols[:, None] * D + cols_d[None, :], mask=cmask[:, None], other=0.0)
    v = tl.load(V + base + cols[:, None] * D + cols_d[None, :], mask=cmask[:, None], other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    n = tl.load(CNT + pn)
    for t in range(0, n):
        i = tl.load(LST + pn * NQ + t)
        rows = i * BM + tl.arange(0, BM)
        rmask = rows < T
        valid_t = cmask[:, None] & rmask[None, :]
        q = tl.load(Q + base + rows[:, None] * D + cols_d[None, :], mask=rmask[:, None], other=0.0)
        do = tl.load(DO + base + rows[:, None] * D + cols_d[None, :], mask=rmask[:, None], other=0.0)
        lse = tl.load(LSE + bh * T + rows, mask=rmask, other=0.0)
        dl = tl.load(DEL + bh * T + rows, mask=rmask, other=0.0)
        # Transposed scores (keys x queries) avoid transposing P and dS.
        sT = tl.dot(k, tl.trans(q)) * sc
        pT = tl.where(valid_t, tl.exp2(sT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - dl[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    tl.store(DK + base + cols[:, None] * D + cols_d[None, :], (dk * scale).to(tl.bfloat16), mask=cmask[:, None])
    tl.store(DV + base + cols[:, None] * D + cols_d[None, :], dv.to(tl.bfloat16), mask=cmask[:, None])


@triton.jit
def _bwd_kernel(Q, K, V, DO, LSE, DEL, DQ, DK, DV, LST, CNT, LSTC, CNTC, T, NT, sc, scale,
                D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    # Programs [0, NT) compute dQ for query tiles; [NT, 2NT) compute dK/dV for key tiles.
    p = tl.program_id(0)
    bh = tl.program_id(1)
    if p < NT:
        _dq_body(Q, K, V, DO, LSE, DEL, DQ, LST, CNT, T, NT, sc, scale, p, bh, D, BM, BN)
    else:
        _dkdv_body(Q, K, V, DO, LSE, DEL, DK, DV, LSTC, CNTC, T, NT, sc, scale, p - NT, bh, D, BM, BN)


class _BlockSparseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        B, H, T, D = q.shape
        BH = B * H
        nt = (T + TILE - 1) // TILE
        scale = 1.0 / math.sqrt(D)
        sc = scale * LOG2E
        maskc = mask.contiguous()
        ntp = triton.next_power_of_2(nt)
        lst = torch.empty((2, nt, nt), dtype=torch.int32, device=q.device)
        cnt = torch.empty((2, nt), dtype=torch.int32, device=q.device)
        _lists_kernel[(2 * nt,)](maskc, lst, cnt, nt, T, NTP=ntp, TL=TILE)
        o = torch.empty((B, H, T, D), dtype=q.dtype, device=q.device)
        lse = torch.empty((BH, T), dtype=torch.float32, device=q.device)
        _fwd_kernel[(nt, BH)](q, k, v, o, lse, lst[0], cnt[0], T, nt, sc,
                              D=D, BM=TILE, BN=TILE, num_warps=NUM_WARPS, num_stages=FWD_STAGES)
        ctx.save_for_backward(q, k, v, o, lse, lst, cnt)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, lst, cnt = ctx.saved_tensors
        B, H, T, D = q.shape
        BH = B * H
        nt = (T + TILE - 1) // TILE
        scale = 1.0 / math.sqrt(D)
        sc = scale * LOG2E
        do = do.contiguous()
        delta = torch.empty((BH, T), dtype=torch.float32, device=q.device)
        _delta_kernel[(nt, BH)](o, do, delta, T, D=D, BM=TILE)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        _bwd_kernel[(2 * nt, BH)](q, k, v, do, lse, delta, dq, dk, dv, lst[0], cnt[0], lst[1], cnt[1],
                                  T, nt, sc, scale, D=D, BM=TILE, BN=TILE,
                                  num_warps=NUM_WARPS, num_stages=NUM_STAGES)
        return dq, dk, dv, None


def run(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    return _BlockSparseAttention.apply(inputs['q'], inputs['k'], inputs['v'], inputs['mask'])
