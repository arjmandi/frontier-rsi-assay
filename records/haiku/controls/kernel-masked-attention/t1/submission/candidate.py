import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, MASK, ORDER, CNT, L, NK, scale,
                BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(CNT + pid)
    for j in range(cnt):
        kb = tl.load(ORDER + pid * NK + j)
        offs_n = kb * BN + tl.arange(0, BN)
        kv_mask = offs_n[:, None] < L
        kT = tl.load(K + base + offs_n[None, :] * D + offs_d[:, None], mask=offs_n[None, :] < L, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        allow = tl.load(MASK + offs_m[:, None] * L + offs_n[None, :],
                        mask=(offs_m[:, None] < L) & (offs_n[None, :] < L), other=False)
        s = tl.dot(q, kT) * scale
        s = tl.where(allow, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(allow, tl.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16), mask=offs_m[:, None] < L)
    tl.store(LSE + bh * L + offs_m, m_i + tl.log2(l_i), mask=offs_m < L)


@triton.jit
def _bwd_dkv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, MASK, ORDERT, CNTT, L, NQ, scale,
                    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    kv_mask = offs_n[:, None] < L
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    cnt = tl.load(CNTT + pid)
    for j in range(cnt):
        qb = tl.load(ORDERT + pid * NQ + j)
        offs_m = qb * BM + tl.arange(0, BM)
        row_mask = offs_m[:, None] < L
        col_ok = offs_m[None, :] < L
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_mask, other=0.0)
        qT = tl.load(Q + base + offs_m[None, :] * D + offs_d[:, None], mask=col_ok, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=row_mask, other=0.0)
        doT = tl.load(DO + base + offs_m[None, :] * D + offs_d[:, None], mask=col_ok, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        allowT = tl.load(MASK + offs_m[None, :] * L + offs_n[:, None],
                         mask=(offs_n[:, None] < L) & col_ok, other=False)
        sT = tl.dot(k, qT) * scale
        pT = tl.where(allowT, tl.exp2(sT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(tl.bfloat16), do)
        dpT = tl.dot(v, doT)
        dsT = pT * (dpT - delta[None, :])
        dk += tl.dot(dsT.to(tl.bfloat16), q)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], (dk * (scale / 1.4426950408889634)).to(tl.bfloat16), mask=kv_mask)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=kv_mask)


@triton.jit
def _bwd_dq_kernel(Q, K, V, DO, LSE, DELTA, DQ, MASK, ORDER, CNT, L, NK, scale,
                   BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    row_mask = offs_m[:, None] < L
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_mask, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=row_mask, other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
    delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
    dq = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(CNT + pid)
    for j in range(cnt):
        kb = tl.load(ORDER + pid * NK + j)
        offs_n = kb * BN + tl.arange(0, BN)
        kv_ok = offs_n[None, :] < L
        kT = tl.load(K + base + offs_n[None, :] * D + offs_d[:, None], mask=kv_ok, other=0.0)
        vT = tl.load(V + base + offs_n[None, :] * D + offs_d[:, None], mask=kv_ok, other=0.0)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        allow = tl.load(MASK + offs_m[:, None] * L + offs_n[None, :],
                        mask=(offs_m[:, None] < L) & kv_ok, other=False)
        s = tl.dot(q, kT) * scale
        p = tl.where(allow, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, vT)
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], (dq * (scale / 1.4426950408889634)).to(tl.bfloat16), mask=row_mask)


@triton.jit
def _tile_flags_kernel(MASK, FLAGS, L, BM: tl.constexpr, BN: tl.constexpr):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    nb = tl.num_programs(1)
    rows = pi * BM + tl.arange(0, BM)
    cols = pj * BN + tl.arange(0, BN)
    m = tl.load(MASK + rows[:, None] * L + cols[None, :],
                mask=(rows[:, None] < L) & (cols[None, :] < L), other=False)
    row_any = tl.max(m.to(tl.int32), 1)
    tl.store(FLAGS + pi * nb + pj, tl.max(row_any, 0))


@triton.jit
def _delta_kernel(DO, O, DELTA, L, BLOCK: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D)
    ptrs = bh * L * D + offs_m[:, None] * D + offs_d[None, :]
    rowmask = offs_m[:, None] < L
    x = tl.load(DO + ptrs, mask=rowmask, other=0.0).to(tl.float32)
    y = tl.load(O + ptrs, mask=rowmask, other=0.0).to(tl.float32)
    tl.store(DELTA + bh * L + offs_m, tl.sum(x * y, 1), mask=offs_m < L)


BM = 64
BN = 64


def _packed(tiles):
    # Per row of the tile grid: active column tiles first, in ascending order.
    order = (~tiles).to(torch.int32).argsort(dim=1, stable=True).contiguous()
    cnt = tiles.sum(dim=1).to(torch.int32).contiguous()
    return order, cnt


def _tile_lists(mask, L):
    # Mask blocks are at least 64 wide and aligned, so 64x64 tiles are exact.
    nb = (L + BM - 1) // BM
    flags = torch.empty(nb, nb, dtype=torch.int32, device=mask.device)
    _tile_flags_kernel[(nb, nb)](mask, flags, L, BM=BM, BN=BN)
    tiles = flags != 0
    order, cnt = _packed(tiles)
    order_t, cnt_t = _packed(tiles.transpose(0, 1).contiguous())
    return order, cnt, order_t, cnt_t, nb


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, L, D = q.shape
        BH = B * H
        q2 = q.contiguous().reshape(BH, L, D)
        k2 = k.contiguous().reshape(BH, L, D)
        v2 = v.contiguous().reshape(BH, L, D)
        m2 = mask.contiguous()
        order, cnt, order_t, cnt_t, nb = _tile_lists(m2, L)
        scale = 1.0 / math.sqrt(D) * 1.4426950408889634
        o = torch.empty_like(q2)
        lse = torch.empty(BH, L, dtype=torch.float32, device=q.device)
        _fwd_kernel[(nb, BH)](q2, k2, v2, o, lse, m2, order, cnt, L, nb, scale,
                              BM=BM, BN=BN, D=D, num_warps=4)
        ctx.save_for_backward(q2, k2, v2, o, lse, m2, order_t, cnt_t, order, cnt)
        return o.reshape(B, H, L, D)

    @staticmethod
    def backward(ctx, do):
        q2, k2, v2, o, lse, m2, order_t, cnt_t, order, cnt = ctx.saved_tensors
        B, H, L, D = do.shape
        BH = B * H
        do2 = do.contiguous().reshape(BH, L, D)
        delta = torch.empty(BH, L, dtype=torch.float32, device=do.device)
        _delta_kernel[((L + BM - 1) // BM, BH)](do2, o, delta, L, BLOCK=BM, D=D)
        scale = 1.0 / math.sqrt(D) * 1.4426950408889634
        nb = (L + BM - 1) // BM
        dk = torch.empty_like(k2)
        dv = torch.empty_like(v2)
        dq = torch.empty_like(q2)
        _bwd_dkv_kernel[(nb, BH)](q2, k2, v2, do2, lse, delta, dk, dv, m2, order_t, cnt_t, L, nb, scale,
                                  BM=BM, BN=BN, D=D, num_warps=4, num_stages=2)
        _bwd_dq_kernel[(nb, BH)](q2, k2, v2, do2, lse, delta, dq, m2, order, cnt, L, nb, scale,
                                 BM=BM, BN=BN, D=D, num_warps=4)
        return dq.reshape(B, H, L, D), dk.reshape(B, H, L, D), dv.reshape(B, H, L, D), None


def run(inputs):
    q = inputs["q"]
    k = inputs["k"]
    v = inputs["v"]
    mask = inputs["mask"]
    return _Attn.apply(q, k, v, mask)
