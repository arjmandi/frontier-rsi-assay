import math
import torch
import triton
import triton.language as tl
from kernel_ops import attention

BM = 64
BN = 64


@triton.jit
def _tile_mask(MP, offs_m, offs_n, T):
    # Raw int8 mask (stride T). Padded query rows attend to all real keys;
    # padded key columns are never attended.
    rows = offs_m[:, None]
    cols = offs_n[None, :]
    raw = tl.load(MP + rows * T + cols, mask=(rows < T) & (cols < T), other=0) != 0
    return tl.where(rows < T, raw, cols < T)


@triton.jit
def _occ_kernel(MP, OCC, T, NKB, BM: tl.constexpr, BN: tl.constexpr):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    rows = pi * BM + tl.arange(0, BM)
    cols = pj * BN + tl.arange(0, BN)
    mt = _tile_mask(MP, rows, cols, T)
    cnt = tl.sum(mt.to(tl.int32))
    tl.store(OCC + pi * NKB + pj, tl.where(cnt > 0, 1, 0))


@triton.jit
def _delta_kernel(DO, O, DL, T, TQ, BM: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    ld = offs_m[:, None] < T
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=ld, other=0.0).to(tl.float32)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=ld, other=0.0).to(tl.float32)
    tl.store(DL + bh * TQ + offs_m, tl.sum(do * o, 1))


@triton.jit
def _fwd_kernel(Q, K, V, O, L, MP, KIDX, KCNT, T, NKB, TQ, qk_scale,
                BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    q_mask = offs_m[:, None] < T
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=q_mask, other=0.0)
    m_i = tl.full([BM], -1.0e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(KCNT + pid_m)
    for jj in range(0, cnt):
        j = tl.load(KIDX + pid_m * NKB + jj)
        offs_n = j * BN + offs_n0
        kv_mask = offs_n[:, None] < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        mt = _tile_mask(MP, offs_m, offs_n, T)
        s = tl.where(mt, tl.dot(q, tl.trans(k)) * qk_scale, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(mt, tl.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16), mask=q_mask)
    tl.store(L + bh * TQ + offs_m, m_i + tl.log2(l_safe), mask=offs_m < T)


@triton.jit
def _bwd_dq_kernel(Q, K, V, DO, L, DL, DQ, MP, KIDX, KCNT, T, NKB, TQ, qk_scale, sm_scale,
                   BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    q_mask = offs_m[:, None] < T
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=q_mask, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=q_mask, other=0.0)
    lse = tl.load(L + bh * TQ + offs_m, mask=offs_m < T, other=0.0)
    dl = tl.load(DL + bh * TQ + offs_m, mask=offs_m < T, other=0.0)
    dq = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(KCNT + pid_m)
    for jj in range(0, cnt):
        j = tl.load(KIDX + pid_m * NKB + jj)
        offs_n = j * BN + offs_n0
        kv_mask = offs_n[:, None] < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        mt = _tile_mask(MP, offs_m, offs_n, T)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.where(mt, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], (dq * sm_scale).to(tl.bfloat16), mask=q_mask)


@triton.jit
def _bwd_dkv_kernel(Q, K, V, DO, L, DL, DK, DV, MP, QIDX, QCNT, T, NQ, TQ, qk_scale, sm_scale,
                    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    kv_mask = offs_n[:, None] < T
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    cnt = tl.load(QCNT + pid_n)
    for ii in range(0, cnt):
        i = tl.load(QIDX + pid_n * NQ + ii)
        offs_m = i * BM + tl.arange(0, BM)
        q_mask = offs_m[:, None] < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=q_mask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=q_mask, other=0.0)
        lse = tl.load(L + bh * TQ + offs_m, mask=offs_m < T, other=0.0)
        dl = tl.load(DL + bh * TQ + offs_m, mask=offs_m < T, other=0.0)
        mt = _tile_mask(MP, offs_m, offs_n, T)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.where(mt, tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], (dk * sm_scale).to(tl.bfloat16), mask=kv_mask)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=kv_mask)


@triton.jit
def _lists_kernel(OCC, IDX, CNT, NB, NBP: tl.constexpr, ROW: tl.constexpr):
    # ROW=1: one program per query tile row i, lists active key blocks j.
    # ROW=0: one program per key block j, lists active query tiles i.
    p = tl.program_id(0)
    r = tl.arange(0, NBP)
    valid = r < NB
    if ROW:
        f = tl.load(OCC + p * NB + r, mask=valid, other=0) != 0
    else:
        f = tl.load(OCC + r * NB + p, mask=valid, other=0) != 0
    fi = f.to(tl.int32)
    pos = tl.cumsum(fi, 0) - 1
    base = p * NB
    tl.store(IDX + base + pos, r, mask=f)
    tl.store(CNT + p, tl.sum(fi))


class _BlockAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mp, kidx, kcnt, qidx, qcnt):
        bh, t, d = q.shape
        nq = kcnt.shape[0]
        nkb = kidx.shape[1]
        tq = nq * BM
        o = torch.empty_like(q)
        lse = torch.empty((bh, tq), dtype=torch.float32, device=q.device)
        qk_scale = (1.0 / math.sqrt(d)) * 1.4426950408889634
        _fwd_kernel[(nq, bh)](q, k, v, o, lse, mp, kidx, kcnt, t, nkb, tq, qk_scale,
                              BM=BM, BN=BN, D=d, num_warps=4, num_stages=2)
        ctx.save_for_backward(q, k, v, o, lse, mp, kidx, kcnt, qidx, qcnt)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, mp, kidx, kcnt, qidx, qcnt = ctx.saved_tensors
        bh, t, d = q.shape
        nq = kcnt.shape[0]
        nkb = kidx.shape[1]
        tq = nq * BM
        do = do.contiguous()
        dl = torch.empty((bh, tq), dtype=torch.float32, device=q.device)
        _delta_kernel[(nq, bh)](do, o, dl, t, tq, BM=BM, D=d, num_warps=4)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        qk_scale = (1.0 / math.sqrt(d)) * 1.4426950408889634
        sm_scale = 1.0 / math.sqrt(d)
        _bwd_dq_kernel[(nq, bh)](q, k, v, do, lse, dl, dq, mp, kidx, kcnt, t, nkb, tq,
                                 qk_scale, sm_scale, BM=BM, BN=BN, D=d, num_warps=4, num_stages=2)
        _bwd_dkv_kernel[(nkb, bh)](q, k, v, do, lse, dl, dk, dv, mp, qidx, qcnt, t, nq, tq,
                                   qk_scale, sm_scale, BM=BM, BN=BN, D=d, num_warps=4, num_stages=1)
        return dq, dk, dv, None, None, None, None, None


def run(inputs):
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask']
    b, h, t, d = q.shape
    if (d not in (16, 32, 64, 128, 256) or q.dtype != torch.bfloat16
            or mask.dtype != torch.bool or mask.dim() != 2
            or mask.shape[0] != t or mask.shape[1] != t):
        return attention(q, k, v, mask)
    nq = (t + BM - 1) // BM
    nkb = (t + BN - 1) // BN
    # The raw int8 view of the mask is read directly by the kernels.
    mp = mask.contiguous().view(torch.int8)
    occ = torch.empty((nq, nkb), dtype=torch.int32, device=q.device)
    _occ_kernel[(nq, nkb)](mp, occ, t, nkb, BM=BM, BN=BN, num_warps=4)
    nkbp = 1
    while nkbp < nkb:
        nkbp *= 2
    nqp = 1
    while nqp < nq:
        nqp *= 2
    kidx = torch.empty((nq, nkb), dtype=torch.int32, device=q.device)
    kcnt = torch.empty((nq,), dtype=torch.int32, device=q.device)
    _lists_kernel[(nq,)](occ, kidx, kcnt, nkb, NBP=nkbp, ROW=1, num_warps=4)
    qidx = torch.empty((nkb, nq), dtype=torch.int32, device=q.device)
    qcnt = torch.empty((nkb,), dtype=torch.int32, device=q.device)
    _lists_kernel[(nkb,)](occ, qidx, qcnt, nq, NBP=nqp, ROW=0, num_warps=4)
    qf = q.contiguous().reshape(b * h, t, d)
    kf = k.contiguous().reshape(b * h, t, d)
    vf = v.contiguous().reshape(b * h, t, d)
    o = _BlockAttention.apply(qf, kf, vf, mp, kidx, kcnt, qidx, qcnt)
    return o.reshape(b, h, t, d)
