import math

import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, RIDX, RCNT, T, sl2, nb, D: tl.constexpr):
    i = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    rows = i * 64 + tl.arange(0, 64)
    dcol = tl.arange(0, D)
    qmask = rows < T
    q = tl.load(Q + bh * T * D + rows[:, None] * D + dcol[None, :], mask=qmask[:, None], other=0.0)
    m = tl.full([64], float("-inf"), tl.float32)
    l = tl.zeros([64], tl.float32)
    acc = tl.zeros([64, D], tl.float32)
    cnt = tl.load(RCNT + i)
    for t in range(0, cnt):
        j = tl.load(RIDX + i * nb + t)
        cols = j * 64 + tl.arange(0, 64)
        cmask = cols < T
        k = tl.load(K + bh * T * D + cols[:, None] * D + dcol[None, :], mask=cmask[:, None], other=0.0)
        v = tl.load(V + bh * T * D + cols[:, None] * D + dcol[None, :], mask=cmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * sl2
        s = tl.where(cmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m - m_new)
        l = l * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = m_new
    out = acc / l[:, None]
    lse = m + tl.log2(l)
    tl.store(O + bh * T * D + rows[:, None] * D + dcol[None, :], out.to(tl.bfloat16), mask=qmask[:, None])
    tl.store(LSE + bh * T + rows, lse, mask=qmask)


@triton.jit
def _bwd_dq_kernel(Q, K, V, DO, LSE, DELTA, DQ, RIDX, RCNT, T, sl2, sm, nb, D: tl.constexpr):
    i = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    rows = i * 64 + tl.arange(0, 64)
    dcol = tl.arange(0, D)
    qmask = rows < T
    q = tl.load(Q + bh * T * D + rows[:, None] * D + dcol[None, :], mask=qmask[:, None], other=0.0)
    do = tl.load(DO + bh * T * D + rows[:, None] * D + dcol[None, :], mask=qmask[:, None], other=0.0)
    lse = tl.load(LSE + bh * T + rows, mask=qmask, other=0.0)
    delta = tl.load(DELTA + bh * T + rows, mask=qmask, other=0.0)
    dq = tl.zeros([64, D], tl.float32)
    cnt = tl.load(RCNT + i)
    for t in range(0, cnt):
        j = tl.load(RIDX + i * nb + t)
        cols = j * 64 + tl.arange(0, 64)
        cmask = cols < T
        k = tl.load(K + bh * T * D + cols[:, None] * D + dcol[None, :], mask=cmask[:, None], other=0.0)
        v = tl.load(V + bh * T * D + cols[:, None] * D + dcol[None, :], mask=cmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * sl2
        s = tl.where(cmask[None, :], s, float("-inf"))
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQ + bh * T * D + rows[:, None] * D + dcol[None, :], (dq * sm).to(tl.bfloat16), mask=qmask[:, None])


@triton.jit
def _bwd_dkv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, CIDX, CCNT, T, sl2, sm, nb, D: tl.constexpr):
    j = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    cols = j * 64 + tl.arange(0, 64)
    dcol = tl.arange(0, D)
    cmask = cols < T
    k = tl.load(K + bh * T * D + cols[:, None] * D + dcol[None, :], mask=cmask[:, None], other=0.0)
    v = tl.load(V + bh * T * D + cols[:, None] * D + dcol[None, :], mask=cmask[:, None], other=0.0)
    dk = tl.zeros([64, D], tl.float32)
    dv = tl.zeros([64, D], tl.float32)
    cnt = tl.load(CCNT + j)
    for t in range(0, cnt):
        i = tl.load(CIDX + j * nb + t)
        rows = i * 64 + tl.arange(0, 64)
        qmask = rows < T
        q = tl.load(Q + bh * T * D + rows[:, None] * D + dcol[None, :], mask=qmask[:, None], other=0.0)
        do = tl.load(DO + bh * T * D + rows[:, None] * D + dcol[None, :], mask=qmask[:, None], other=0.0)
        lse = tl.load(LSE + bh * T + rows, mask=qmask, other=0.0)
        delta = tl.load(DELTA + bh * T + rows, mask=qmask, other=0.0)
        sT = tl.dot(k, tl.trans(q)) * sl2
        sT = tl.where(cmask[:, None], sT, float("-inf"))
        pT = tl.exp2(sT - lse[None, :])
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, tl.trans(do))
        dsT = pT * (dpT - delta[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    tl.store(DK + bh * T * D + cols[:, None] * D + dcol[None, :], (dk * sm).to(tl.bfloat16), mask=cmask[:, None])
    tl.store(DV + bh * T * D + cols[:, None] * D + dcol[None, :], dv.to(tl.bfloat16), mask=cmask[:, None])


@triton.jit
def _tiles_kernel(MASK, IDX, CNT, T, nb, NBP: tl.constexpr):
    r = tl.program_id(0)
    w = tl.program_id(1)
    c = tl.arange(0, NBP)
    valid = c < nb
    i = c * w + r * (1 - w)
    j = c * (1 - w) + r * w
    act = tl.load(MASK + i * 64 * T + j * 64, mask=valid, other=0).to(tl.int32)
    act = tl.where(c == r, 1, act) * valid.to(tl.int32)
    pos = tl.cumsum(act, 0) - 1
    cnt = tl.sum(act, 0)
    tl.store(IDX + w * nb * nb + r * nb + pos, c, mask=act != 0)
    tl.store(CNT + w * nb + r, cnt)


@triton.jit
def _delta_kernel(DO, O, DELTA, N, D: tl.constexpr):
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    dcol = tl.arange(0, D)
    m = rows < N
    do = tl.load(DO + rows[:, None] * D + dcol[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    o = tl.load(O + rows[:, None] * D + dcol[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    tl.store(DELTA + rows, tl.sum(do * o, 1), mask=m)


class _BlockAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, idx, cnt):
        B, H, T, D = q.shape
        nb = (T + 63) // 64
        sm = 1.0 / math.sqrt(D)
        sl2 = sm * 1.4426950408889634
        o = torch.empty_like(q)
        lse = torch.empty((B, H, T), dtype=torch.float32, device=q.device)
        _fwd_kernel[(nb, B * H)](q, k, v, o, lse, idx[0], cnt[0], T, sl2, nb, D=D, num_warps=4, num_stages=2)
        ctx.save_for_backward(q, k, v, o, lse, idx, cnt)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, idx, cnt = ctx.saved_tensors
        B, H, T, D = q.shape
        nb = (T + 63) // 64
        sm = 1.0 / math.sqrt(D)
        sl2 = sm * 1.4426950408889634
        do = do.contiguous()
        delta = torch.empty((B, H, T), dtype=torch.float32, device=q.device)
        _delta_kernel[((B * H * T + 63) // 64,)](do, o, delta, B * H * T, D=D, num_warps=4)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        _bwd_dq_kernel[(nb, B * H)](q, k, v, do, lse, delta, dq, idx[0], cnt[0], T, sl2, sm, nb, D=D, num_warps=4, num_stages=2)
        _bwd_dkv_kernel[(nb, B * H)](q, k, v, do, lse, delta, dk, dv, idx[1], cnt[1], T, sl2, sm, nb, D=D, num_warps=4, num_stages=2)
        return dq, dk, dv, None, None


def run(inputs):
    q = inputs["q"].contiguous()
    k = inputs["k"].contiguous()
    v = inputs["v"].contiguous()
    mask = inputs["mask"].contiguous()
    T = q.shape[2]
    nb = (T + 63) // 64
    # Tile lists on the 64-wide grid, built on the GPU in one launch.
    # Row lists (w=0) and column lists (w=1); diagonal tiles are always active.
    idx = torch.empty((2, nb, nb), dtype=torch.int32, device=q.device)
    cnt = torch.empty((2, nb), dtype=torch.int32, device=q.device)
    _tiles_kernel[(nb, 2)](mask, idx, cnt, T, nb, NBP=triton.next_power_of_2(nb), num_warps=1)
    return _BlockAttention.apply(q, k, v, idx, cnt)
