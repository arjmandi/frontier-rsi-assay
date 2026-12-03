# Block-sparse flash attention (forward + backward) in Triton.
# Promises from the statement / input maker (built on, not re-checked):
#  - q, k, v: [batch, heads, length, head_dim] BF16, contiguous; length 256..8192 (not always a tile multiple)
#  - mask: [length, length] Boolean, shared by all batches and heads; block-constant on blocks of
#    width 64 or 128 (so constant on aligned 64-tiles), diagonal blocks always True (no empty rows).
#  - gradients w.r.t. q, k, v are required; the loss is a mean of squares of the outputs.
# Tile = 64. Tile-level mask bm[qt, kt] = mask[qt*64, kt*64] is exact for block widths 64 and 128.
# Active tiles are skipped by a branch on the flag (no nonzero(): a host sync would break the CUDA graph).
# The dK/dV kernel reads a transposed flag copy along a contiguous row (bmt), so each read is contiguous.
# Softmax runs in base 2: the score scale is folded with log2(e), exp2 and log2 are used, and lse is
# stored in base-2 units. The dQ and dK results are scaled back by 1/log2(e) times 1/sqrt(D).
# Length padding: bounds masks on loads and stores. Head dim is padded to a power of two (DP),
# with the real D masked (head dims 96 and 192 occur in the range panel).
# Memory: extra buffers are fp32 lse and delta [batch, heads, length], the tile flags [length/64]^2 and
# the dS tiles [batch*heads, nt, nt, 64, 64] bf16 (written only on active tiles, untouched elsewhere);
# no [length, length] buffer is made.
# dS: the dK/dV kernel writes dS = P * (dP - delta) per active tile; the dQ kernel reads it (no recompute).

import math
import triton
import triton.language as tl
import torch


@triton.jit
def delta_kernel(DO, O, DELTA, L, D: tl.constexpr, DP: tl.constexpr, T: tl.constexpr):
    qt = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    sbase = bh * L
    rows = qt * T + tl.arange(0, T)
    cd = tl.arange(0, DP)
    dm = cd < D
    rmask = rows < L
    do = tl.load(DO + base + rows[:, None] * D + cd[None, :], mask=rmask[:, None] & dm[None, :], other=0.0)
    o = tl.load(O + base + rows[:, None] * D + cd[None, :], mask=rmask[:, None] & dm[None, :], other=0.0)
    dl = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(DELTA + sbase + rows, dl, mask=rmask)


@triton.jit
def fwd_kernel(Q, K, V, O, LSE, BM, L, D: tl.constexpr, scale2, NT, DP: tl.constexpr, T: tl.constexpr):
    qt = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    sbase = bh * L
    rows = qt * T + tl.arange(0, T)
    cd = tl.arange(0, DP)
    dm = cd < D
    rmask = rows < L
    q = tl.load(Q + base + rows[:, None] * D + cd[None, :], mask=rmask[:, None] & dm[None, :], other=0.0)
    m_i = tl.full([T], -1e30, tl.float32)
    l_i = tl.zeros([T], tl.float32)
    acc = tl.zeros([T, DP], tl.float32)
    for kt in range(NT):
        flag = tl.load(BM + qt * NT + kt).to(tl.int32)
        if flag != 0:
            kc = kt * T + tl.arange(0, T)
            kmask = kc < L
            k = tl.load(K + base + kc[:, None] * D + cd[None, :], mask=kmask[:, None] & dm[None, :], other=0.0)
            v = tl.load(V + base + kc[:, None] * D + cd[None, :], mask=kmask[:, None] & dm[None, :], other=0.0)
            s = tl.dot(q, tl.trans(k)) * scale2
            if kt * T + T > L:
                s = tl.where(kmask[None, :], s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    out = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + rows[:, None] * D + cd[None, :], out.to(tl.bfloat16), mask=rmask[:, None] & dm[None, :])
    tl.store(LSE + sbase + rows, lse, mask=rmask)


@triton.jit
def bwd_dq_kernel(K, DS, DQ, BM, L, D: tl.constexpr, scale_ln, NT, DP: tl.constexpr, T: tl.constexpr):
    qt = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    rows = qt * T + tl.arange(0, T)
    cd = tl.arange(0, DP)
    dm = cd < D
    rmask = rows < L
    tr = tl.arange(0, T)
    dsb = bh.to(tl.int64) * (NT * NT * T * T)
    acc = tl.zeros([T, DP], tl.float32)
    for kt in range(NT):
        flag = tl.load(BM + qt * NT + kt).to(tl.int32)
        if flag != 0:
            kc = kt * T + tl.arange(0, T)
            kmask = kc < L
            k = tl.load(K + base + kc[:, None] * D + cd[None, :], mask=kmask[:, None] & dm[None, :], other=0.0)
            dst = tl.load(DS + dsb + (qt * NT + kt) * (T * T) + tr[None, :] * T + tr[:, None])
            acc += tl.dot(dst, k)
    acc = acc * scale_ln
    tl.store(DQ + base + rows[:, None] * D + cd[None, :], acc.to(tl.bfloat16), mask=rmask[:, None] & dm[None, :])


@triton.jit
def bwd_dkv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, DS, BM, L, D: tl.constexpr, scale2, scale_ln, NT, DP: tl.constexpr, T: tl.constexpr):
    kt = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    sbase = bh * L
    kc = kt * T + tl.arange(0, T)
    cd = tl.arange(0, DP)
    dm = cd < D
    kmask = kc < L
    tr = tl.arange(0, T)
    dsb = bh.to(tl.int64) * (NT * NT * T * T)
    k = tl.load(K + base + kc[:, None] * D + cd[None, :], mask=kmask[:, None] & dm[None, :], other=0.0)
    v = tl.load(V + base + kc[:, None] * D + cd[None, :], mask=kmask[:, None] & dm[None, :], other=0.0)
    dk = tl.zeros([T, DP], tl.float32)
    dv = tl.zeros([T, DP], tl.float32)
    fnext = tl.load(BM + kt * NT).to(tl.int32)
    for qt in range(NT):
        flag = fnext
        fnext = tl.load(BM + kt * NT + tl.minimum(qt + 1, NT - 1)).to(tl.int32)
        if flag != 0:
            qr = qt * T + tl.arange(0, T)
            rmask = qr < L
            qc = tl.minimum(qr, L - 1)
            q = tl.load(Q + base + qc[:, None] * D + cd[None, :], mask=dm[None, :], other=0.0)
            do = tl.load(DO + base + qc[:, None] * D + cd[None, :], mask=dm[None, :], other=0.0)
            lse = tl.load(LSE + sbase + qr, mask=rmask, other=1e30)
            dl = tl.load(DELTA + sbase + qr, mask=rmask, other=0.0)
            sT = tl.dot(k, tl.trans(q)) * scale2
            pT = tl.exp2(sT - lse[None, :])
            dv += tl.dot(pT.to(tl.bfloat16), do)
            dpT = tl.dot(v, tl.trans(do))
            dsT = pT * (dpT - dl[None, :])
            dsb16 = dsT.to(tl.bfloat16)
            dk += tl.dot(dsb16, q)
            tl.store(DS + dsb + (qt * NT + kt) * (T * T) + tr[:, None] * T + tr[None, :], dsb16)
    dk = dk * scale_ln
    tl.store(DK + base + kc[:, None] * D + cd[None, :], dk.to(tl.bfloat16), mask=kmask[:, None] & dm[None, :])
    tl.store(DV + base + kc[:, None] * D + cd[None, :], dv.to(tl.bfloat16), mask=kmask[:, None] & dm[None, :])


class BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bm):
        B = q.shape[0]
        H = q.shape[1]
        L = q.shape[2]
        D = q.shape[3]
        nt = bm.shape[0]
        DP = 16
        while DP < D:
            DP = DP * 2
        scale_ln = 1.0 / math.sqrt(D)
        scale2 = scale_ln * 1.4426950408889634
        o = torch.empty_like(q)
        lse = torch.empty((B, H, L), dtype=torch.float32, device=q.device)
        fwd_kernel[(nt, B * H)](q, k, v, o, lse, bm, L, D, scale2, nt, DP=DP, T=64)
        ctx.save_for_backward(q, k, v, o, lse, bm)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, bm = ctx.saved_tensors
        B = q.shape[0]
        H = q.shape[1]
        L = q.shape[2]
        D = q.shape[3]
        nt = bm.shape[0]
        DP = 16
        while DP < D:
            DP = DP * 2
        scale_ln = 1.0 / math.sqrt(D)
        scale2 = scale_ln * 1.4426950408889634
        do = do.contiguous()
        delta = torch.empty_like(lse)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        ds = torch.empty((B * H, nt, nt, 64, 64), dtype=torch.bfloat16, device=q.device)
        delta_kernel[(nt, B * H)](do, o, delta, L, D, DP=DP, T=64)
        bmt = bm.transpose(0, 1).contiguous()
        bwd_dkv_kernel[(nt, B * H)](q, k, v, do, lse, delta, dk, dv, ds, bmt, L, D, scale2, scale_ln, nt, DP=DP, T=64)
        bwd_dq_kernel[(nt, B * H)](k, ds, dq, bm, L, D, scale_ln, nt, DP=DP, T=64)
        return dq, dk, dv, None


def run(inputs):
    q = inputs['q'].contiguous()
    k = inputs['k'].contiguous()
    v = inputs['v'].contiguous()
    bm = inputs['mask'][::64, ::64].contiguous()
    return BlockAttn.apply(q, k, v, bm)
