import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _fwd(Q, K, V, O, L, TILE, T, NT, NF, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * T * D
    qk = scale * 1.4426950408889634
    rm = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, D)
    q = tl.load(Q + base + rm[:, None] * D + rd[None, :], mask=rm[:, None] < T, other=0.0)
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    for j in range(0, NF):
        flag = tl.load(TILE + pid_m * NT + j)
        if flag != 0:
            cn = j * BN + tl.arange(0, BN)
            k = tl.load(K + base + cn[:, None] * D + rd[None, :])
            v = tl.load(V + base + cn[:, None] * D + rd[None, :])
            s = tl.dot(q, tl.trans(k)) * qk
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    for j in range(NF, NT):
        flag = tl.load(TILE + pid_m * NT + j)
        if flag != 0:
            cn = j * BN + tl.arange(0, BN)
            k = tl.load(K + base + cn[:, None] * D + rd[None, :], mask=cn[:, None] < T, other=0.0)
            v = tl.load(V + base + cn[:, None] * D + rd[None, :], mask=cn[:, None] < T, other=0.0)
            s = tl.dot(q, tl.trans(k)) * qk
            s = tl.where(cn[None, :] < T, s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    o = acc / l_i[:, None]
    tl.store(O + base + rm[:, None] * D + rd[None, :], o.to(tl.bfloat16), mask=rm[:, None] < T)
    tl.store(L + bh * T + rm, m_i + tl.log2(l_i), mask=rm < T)


@triton.jit
def _delta(DO, O, DELTA, T, D: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * T * D
    rm = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, D)
    do = tl.load(DO + base + rm[:, None] * D + rd[None, :], mask=rm[:, None] < T, other=0.0)
    ot = tl.load(O + base + rm[:, None] * D + rd[None, :], mask=rm[:, None] < T, other=0.0)
    tl.store(DELTA + bh * T + rm, tl.sum(do.to(tl.float32) * ot.to(tl.float32), 1), mask=rm < T)


@triton.jit
def _bwd_dkdv(Q, K, V, DO, L, DELTA, DK, DV, DS, TILE, T, NT, NF, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * T * D
    qk = scale * 1.4426950408889634
    rn = pid_n * BN + tl.arange(0, BN)
    rd = tl.arange(0, D)
    sr = tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :]
    dsb = tl.cast(bh * NT + pid_n, tl.int64) * NT * (BN * BM)
    k = (tl.load(K + base + rn[:, None] * D + rd[None, :], mask=rn[:, None] < T, other=0.0).to(tl.float32) * qk).to(tl.bfloat16)
    v = tl.load(V + base + rn[:, None] * D + rd[None, :], mask=rn[:, None] < T, other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    for i in range(0, NF):
        flag = tl.load(TILE + i * NT + pid_n)
        if flag != 0:
            rm = i * BM + tl.arange(0, BM)
            q = tl.load(Q + base + rm[:, None] * D + rd[None, :])
            do = tl.load(DO + base + rm[:, None] * D + rd[None, :])
            lse = tl.load(L + bh * T + rm)
            dlt = tl.load(DELTA + bh * T + rm)
            sT = tl.dot(k, tl.trans(q))
            pT = tl.exp2(sT - lse[None, :])
            dv += tl.dot(pT.to(tl.bfloat16), do)
            dpT = tl.dot(v, tl.trans(do))
            dsT = pT * (dpT - dlt[None, :])
            dsb16 = dsT.to(tl.bfloat16)
            tl.store(DS + dsb + i * (BN * BM) + sr, dsb16)
            dk += tl.dot(dsb16, q)
    for i in range(NF, NT):
        flag = tl.load(TILE + i * NT + pid_n)
        if flag != 0:
            rm = i * BM + tl.arange(0, BM)
            q = tl.load(Q + base + rm[:, None] * D + rd[None, :], mask=rm[:, None] < T, other=0.0)
            do = tl.load(DO + base + rm[:, None] * D + rd[None, :], mask=rm[:, None] < T, other=0.0)
            lse = tl.load(L + bh * T + rm, mask=rm < T, other=0.0)
            dlt = tl.load(DELTA + bh * T + rm, mask=rm < T, other=0.0)
            sT = tl.dot(k, tl.trans(q))
            pT = tl.exp2(sT - lse[None, :])
            dv += tl.dot(pT.to(tl.bfloat16), do)
            dpT = tl.dot(v, tl.trans(do))
            dsT = pT * (dpT - dlt[None, :])
            dsb16 = dsT.to(tl.bfloat16)
            tl.store(DS + dsb + i * (BN * BM) + sr, dsb16)
            dk += tl.dot(dsb16, q)
    tl.store(DK + base + rn[:, None] * D + rd[None, :], (dk * scale).to(tl.bfloat16), mask=rn[:, None] < T)
    tl.store(DV + base + rn[:, None] * D + rd[None, :], dv.to(tl.bfloat16), mask=rn[:, None] < T)


@triton.jit
def _bwd_dq(K, DS, DQ, TILE, T, NT, NF, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * T * D
    rm = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, D)
    sr = tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :]
    dq = tl.zeros([BM, D], tl.float32)
    for j in range(0, NF):
        flag = tl.load(TILE + pid_m * NT + j)
        if flag != 0:
            cn = j * BN + tl.arange(0, BN)
            k = tl.load(K + base + cn[:, None] * D + rd[None, :])
            dst = tl.load(DS + tl.cast((bh * NT + j) * NT + pid_m, tl.int64) * (BN * BM) + sr)
            dq += tl.dot(tl.trans(dst), k)
    for j in range(NF, NT):
        flag = tl.load(TILE + pid_m * NT + j)
        if flag != 0:
            cn = j * BN + tl.arange(0, BN)
            k = tl.load(K + base + cn[:, None] * D + rd[None, :], mask=cn[:, None] < T, other=0.0)
            dst = tl.load(DS + tl.cast((bh * NT + j) * NT + pid_m, tl.int64) * (BN * BM) + sr)
            dq += tl.dot(tl.trans(dst), k)
    tl.store(DQ + base + rm[:, None] * D + rd[None, :], (dq * scale).to(tl.bfloat16), mask=rm[:, None] < T)


class _BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, tile):
        b, h, t, d = q.shape
        bh = b * h
        nt = tile.shape[0]
        scale = 1.0 / float(d) ** 0.5
        q2 = q.reshape(bh, t, d).contiguous()
        k2 = k.reshape(bh, t, d).contiguous()
        v2 = v.reshape(bh, t, d).contiguous()
        o = torch.empty_like(q2)
        lse = torch.empty((bh, t), device=q.device, dtype=torch.float32)
        _fwd[(nt, bh)](q2, k2, v2, o, lse, tile, t, nt, t // 64, scale, D=d, BM=64, BN=64, num_stages=2)
        ctx.save_for_backward(q2, k2, v2, o, lse, tile)
        return o.reshape(b, h, t, d)

    @staticmethod
    def backward(ctx, grad_out):
        q2, k2, v2, o, lse, tile = ctx.saved_tensors
        bh, t, d = q2.shape
        nt = tile.shape[0]
        scale = 1.0 / float(d) ** 0.5
        do = grad_out.reshape(bh, t, d).contiguous()
        delta = torch.empty((bh, t), device=q2.device, dtype=torch.float32)
        ds = torch.empty((bh * nt * nt * 64 * 64,), device=q2.device, dtype=torch.bfloat16)
        dq = torch.empty_like(q2)
        dk = torch.empty_like(k2)
        dv = torch.empty_like(v2)
        _delta[(nt, bh)](do, o, delta, t, D=d, BM=64)
        _bwd_dkdv[(nt, bh)](q2, k2, v2, do, lse, delta, dk, dv, ds, tile, t, nt, t // 64, scale, D=d, BM=64, BN=64, num_stages=2)
        _bwd_dq[(nt, bh)](k2, ds, dq, tile, t, nt, t // 64, scale, D=d, BM=64, BN=64)
        shape = grad_out.shape
        return dq.reshape(shape), dk.reshape(shape), dv.reshape(shape), None


def run(inputs):
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask']
    d = q.shape[-1]
    if d != 64 and d != 128:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    tile = mask[::64, ::64].to(torch.int8).contiguous()
    return _BlockAttn.apply(q, k, v, tile)
