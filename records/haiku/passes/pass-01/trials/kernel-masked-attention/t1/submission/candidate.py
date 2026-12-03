import math
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

BLK = 64
NWF = 4
NSF = 2
NWQ = 4
NSQ = 4
NWK = 4
NSK = 1
NSF64 = 3
NSQ64 = 3
NSK64 = 3


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, MASK, CNT, ORD, T, NT, scale, DH: tl.constexpr, BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BLOCK + tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)
    offs_d = tl.arange(0, DH)
    m_ok = offs_m < T
    base = bh * T * DH
    q = tl.load(Q + base + offs_m[:, None] * DH + offs_d[None, :], mask=m_ok[:, None], other=0.0)
    m_i = tl.full((BLOCK,), -1e30, tl.float32)
    l_i = tl.zeros((BLOCK,), dtype=tl.float32)
    acc = tl.zeros((BLOCK, DH), dtype=tl.float32)
    cnt = tl.load(CNT + pid_m)
    for idx in range(cnt):
        e = tl.load(ORD + pid_m * NT + idx)
        jb = e >> 1
        offs_k = jb * BLOCK + offs_n
        k_ok = offs_k < T
        k = tl.load(K + base + offs_k[:, None] * DH + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(V + base + offs_k[:, None] * DH + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        if (e & 1) == 1:
            s = tl.dot(q, tl.trans(k)) * scale
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
        else:
            am = tl.load(MASK + offs_m[:, None] * T + offs_k[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0)
            valid = am != 0
            s = tl.dot(q, tl.trans(k)) * scale
            s = tl.where(valid, s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(valid, tl.exp2(s - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    out = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * DH + offs_d[None, :], out.to(tl.bfloat16), mask=m_ok[:, None])
    tl.store(LSE + bh * T + offs_m, lse, mask=m_ok)


@triton.jit
def _dd_kernel(DO, O, DDB, T, DH: tl.constexpr, BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, DH)
    m_ok = offs_m < T
    base = bh * T * DH
    do = tl.load(DO + base + offs_m[:, None] * DH + offs_d[None, :], mask=m_ok[:, None], other=0.0)
    o = tl.load(O + base + offs_m[:, None] * DH + offs_d[None, :], mask=m_ok[:, None], other=0.0)
    dd = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(DDB + bh * T + offs_m, dd, mask=m_ok)


@triton.jit
def _bwd_dq_ds_kernel(K, DS, CNT, ORD, DQ, T, NT, scale, DH: tl.constexpr, BLOCK: tl.constexpr):
    pid_m = NT - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BLOCK + tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)
    r_loc = tl.arange(0, BLOCK)
    offs_d = tl.arange(0, DH)
    m_ok = offs_m < T
    base = bh * T * DH
    dq = tl.zeros((BLOCK, DH), dtype=tl.float32)
    cnt = tl.load(CNT + pid_m)
    for idx in range(cnt):
        jb = tl.load(ORD + pid_m * NT + idx) >> 1
        offs_k = jb * BLOCK + offs_n
        k_ok = offs_k < T
        k = tl.load(K + base + offs_k[:, None] * DH + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        tile =((bh * NT + pid_m) * NT + jb).to(tl.int64)
        ds = tl.load(DS + tile * (BLOCK * BLOCK) + r_loc[:, None] * BLOCK + offs_n[None, :])
        dq += tl.dot(ds, k)
    dq = dq * (scale * 0.6931471805599453)
    tl.store(DQ + base + offs_m[:, None] * DH + offs_d[None, :], dq.to(tl.bfloat16), mask=m_ok[:, None])


@triton.jit
def _bwd_dkv_kernel(Q, K, V, DO, LSE, DDB, MASK, CNT, ORD, DK, DV, DS, T, NT, scale, DH: tl.constexpr, BLOCK: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * BLOCK + tl.arange(0, BLOCK)
    offs_r = tl.arange(0, BLOCK)
    offs_d = tl.arange(0, DH)
    n_ok = offs_n < T
    base = bh * T * DH
    k = tl.load(K + base + offs_n[:, None] * DH + offs_d[None, :], mask=n_ok[:, None], other=0.0)
    v = tl.load(V + base + offs_n[:, None] * DH + offs_d[None, :], mask=n_ok[:, None], other=0.0)
    dk = tl.zeros((BLOCK, DH), dtype=tl.float32)
    dv = tl.zeros((BLOCK, DH), dtype=tl.float32)
    cnt = tl.load(CNT + pid_n)
    for idx in range(cnt):
        e = tl.load(ORD + pid_n * NT + idx)
        ib = e >> 1
        rows = ib * BLOCK + offs_r
        m_ok = rows < T
        q = tl.load(Q + base + rows[:, None] * DH + offs_d[None, :], mask=m_ok[:, None], other=0.0)
        do = tl.load(DO + base + rows[:, None] * DH + offs_d[None, :], mask=m_ok[:, None], other=0.0)
        lse = tl.load(LSE + bh * T + rows, mask=m_ok, other=0.0)
        dd = tl.load(DDB + bh * T + rows, mask=m_ok, other=0.0)
        fb = (e & 1) == 1
        nf = (e & 1) == 0
        am = tl.load(MASK + rows[:, None] * T + offs_n[None, :], mask=(m_ok[:, None] & n_ok[None, :]) & nf, other=0)
        valid = (am != 0) | fb
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dd[:, None])
        ds_b = ds.to(tl.bfloat16)
        tile = ((bh * NT + ib) * NT + pid_n).to(tl.int64)
        tl.store(DS + tile * (BLOCK * BLOCK) + offs_r[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :], ds_b)
        dk += tl.dot(tl.trans(ds_b), q)
    dk = dk * (scale * 0.6931471805599453)
    tl.store(DK + base + offs_n[:, None] * DH + offs_d[None, :], dk.to(tl.bfloat16), mask=n_ok[:, None])
    tl.store(DV + base + offs_n[:, None] * DH + offs_d[None, :], dv.to(tl.bfloat16), mask=n_ok[:, None])


@triton.jit
def _tile_flags_kernel(MASK, TILE, T, NT, BLOCK: tl.constexpr):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    offs_r = pi * BLOCK + tl.arange(0, BLOCK)
    offs_c = pj * BLOCK + tl.arange(0, BLOCK)
    t = tl.load(MASK + offs_r[:, None] * T + offs_c[None, :], mask=(offs_r < T)[:, None] & (offs_c < T)[None, :], other=0)
    tv = t.to(tl.int32)
    act = tl.max(tl.max(tv, 1), 0)
    full = tl.min(tl.min(tv, 1), 0)
    tl.store(TILE + pi * NT + pj, tl.where(act > 0, 1 + full, 0))


@triton.jit
def _compact_both_kernel(TILE, ORD_R, CNT_R, ORD_C, CNT_C, NT, NTP: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, NTP)
    ok = offs < NT
    if pid < NT:
        f = tl.load(TILE + pid * NT + offs, mask=ok, other=0)
        a = (f != 0).to(tl.int32)
        pos = tl.cumsum(a, 0) - 1
        tl.store(ORD_R + pid * NT + pos, offs * 2 + (f == 2).to(tl.int32), mask=(a != 0) & ok)
        tl.store(CNT_R + pid, tl.sum(a, 0))
    else:
        c = pid - NT
        g = tl.load(TILE + offs * NT + c, mask=ok, other=0)
        b = (g != 0).to(tl.int32)
        posc = tl.cumsum(b, 0) - 1
        tl.store(ORD_C + c * NT + posc, offs * 2 + (g == 2).to(tl.int32), mask=(b != 0) & ok)
        tl.store(CNT_C + c, tl.sum(b, 0))


class _BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, T, D = q.shape
        BH = B * H
        nT = (T + BLK - 1) // BLK
        qf = q.reshape(BH, T, D).contiguous()
        kf = k.reshape(BH, T, D).contiguous()
        vf = v.reshape(BH, T, D).contiguous()
        m8 = mask.contiguous()
        flags = torch.empty((nT, nT), dtype=torch.int32, device=q.device)
        order = torch.empty((nT, nT), dtype=torch.int32, device=q.device)
        cnt = torch.empty((nT,), dtype=torch.int32, device=q.device)
        order2 = torch.empty((nT, nT), dtype=torch.int32, device=q.device)
        cnt2 = torch.empty((nT,), dtype=torch.int32, device=q.device)
        ntp = 128
        if nT <= 64:
            ntp = 64
        if nT <= 32:
            ntp = 32
        if nT <= 16:
            ntp = 16
        _tile_flags_kernel[(nT, nT)](m8, flags, T, nT, BLK)
        _compact_both_kernel[(2 * nT,)](flags, order, cnt, order2, cnt2, nT, ntp)
        o = torch.empty((BH, T, D), dtype=q.dtype, device=q.device)
        lse = torch.empty((BH, T), dtype=torch.float32, device=q.device)
        scale = (1.0 / math.sqrt(D)) * 1.4426950408889634
        _fwd_kernel[(nT, BH)](qf, kf, vf, o, lse, m8, cnt, order, T, nT, scale, D, BLK, num_warps=NWF, num_stages=(NSF if D == 128 else NSF64))
        ctx.save_for_backward(qf, kf, vf, o, lse, m8, cnt, order, cnt2, order2)
        return o.reshape(B, H, T, D)

    @staticmethod
    def backward(ctx, grad_out):
        qf, kf, vf, o, lse, m8, cnt, order, cnt2, order2 = ctx.saved_tensors
        BH, T, D = qf.shape
        nT = (T + BLK - 1) // BLK
        do = grad_out.reshape(BH, T, D).to(torch.bfloat16).contiguous()
        ddb = torch.empty((BH, T), dtype=torch.float32, device=qf.device)
        dq = torch.empty_like(qf)
        dk = torch.empty_like(kf)
        dv = torch.empty_like(vf)
        scale = (1.0 / math.sqrt(D)) * 1.4426950408889634
        per_head = nT * nT * BLK * BLK * 2
        ch = max(1, min(BH, (4 << 30) // per_head))
        for s in range(0, BH, ch):
            e = min(BH, s + ch)
            n = e - s
            dsb = torch.empty((n, nT, nT, BLK, BLK), dtype=torch.bfloat16, device=qf.device)
            _dd_kernel[(nT, n)](do[s:e], o[s:e], ddb[s:e], T, D, BLK)
            _bwd_dkv_kernel[(nT, n)](qf[s:e], kf[s:e], vf[s:e], do[s:e], lse[s:e], ddb[s:e], m8, cnt2, order2, dk[s:e], dv[s:e], dsb, T, nT, scale, D, BLK, num_warps=NWK, num_stages=(NSK if D == 128 else NSK64))
            _bwd_dq_ds_kernel[(nT, n)](kf[s:e], dsb, cnt, order, dq[s:e], T, nT, scale, D, BLK, num_warps=NWQ, num_stages=(NSQ if D == 128 else NSQ64))
        shape = grad_out.shape
        return dq.reshape(shape), dk.reshape(shape), dv.reshape(shape), None


def run(inputs):
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask']
    T = q.shape[2]
    shared = mask.dim() == 2 and mask.dtype == torch.bool and mask.shape[0] == T and mask.shape[1] == T
    if q.shape[-1] != 64 and q.shape[-1] != 128 or not shared:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(torch.bool))
    return _BlockAttn.apply(q, k, v, mask)
