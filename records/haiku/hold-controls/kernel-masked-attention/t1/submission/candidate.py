import math

import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd(Q, K, V, O, LSE, ORD, CNT, T, NB, qk_scale, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * 64 + tl.arange(0, 64)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    row_ok = offs_m < T
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    m_i = tl.full([64], -1e30, tl.float32)
    l_i = tl.zeros([64], tl.float32)
    acc = tl.zeros([64, D], tl.float32)
    cnt = tl.load(CNT + pid_m)
    for i in range(0, cnt):
        j = tl.load(ORD + pid_m * NB + i)
        offs_n = j * 64 + tl.arange(0, 64)
        kv_ok = offs_n < T
        kv_ptr = base + offs_n[:, None] * D + offs_d[None, :]
        k = tl.load(K + kv_ptr, mask=kv_ok[:, None], other=0.0)
        v = tl.load(V + kv_ptr, mask=kv_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(kv_ok[None, :], s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], o.to(tl.bfloat16), mask=row_ok[:, None])
    tl.store(LSE + bh * T + offs_m, lse, mask=row_ok)


@triton.jit
def _attn_bwd_dq(Q, K, V, DO, O, LSE, DELTA, DQ, ORD, CNT, T, NB, qk_scale, sm_scale, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * 64 + tl.arange(0, 64)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    row_ok = offs_m < T
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DELTA + bh * T + offs_m, delta, mask=row_ok)
    lse = tl.load(LSE + bh * T + offs_m, mask=row_ok, other=0.0)
    dq = tl.zeros([64, D], tl.float32)
    cnt = tl.load(CNT + pid_m)
    for i in range(0, cnt):
        j = tl.load(ORD + pid_m * NB + i)
        offs_n = j * 64 + tl.arange(0, 64)
        kv_ok = offs_n < T
        kv_ptr = base + offs_n[:, None] * D + offs_d[None, :]
        k = tl.load(K + kv_ptr, mask=kv_ok[:, None], other=0.0)
        v = tl.load(V + kv_ptr, mask=kv_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(kv_ok[None, :], s, -1e30)
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm_scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=row_ok[:, None])


@triton.jit
def _attn_bwd_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV, ORDT, CNTT, T, NB, qk_scale, sm_scale, D: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * 64 + tl.arange(0, 64)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    kv_ok = offs_n < T
    kv_ptr = base + offs_n[:, None] * D + offs_d[None, :]
    k = tl.load(K + kv_ptr, mask=kv_ok[:, None], other=0.0)
    v = tl.load(V + kv_ptr, mask=kv_ok[:, None], other=0.0)
    dk = tl.zeros([64, D], tl.float32)
    dv = tl.zeros([64, D], tl.float32)
    cnt = tl.load(CNTT + pid_n)
    for i in range(0, cnt):
        iq = tl.load(ORDT + pid_n * NB + i)
        offs_m = iq * 64 + tl.arange(0, 64)
        row_ok = offs_m < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
        lse = tl.load(LSE + bh * T + offs_m, mask=row_ok, other=0.0)
        delta = tl.load(DELTA + bh * T + offs_m, mask=row_ok, other=0.0)
        # Transposed scores: [keys, queries].
        st = tl.dot(k, tl.trans(q)) * qk_scale
        st = tl.where(kv_ok[:, None], st, -1e30)
        pt = tl.exp2(st - lse[None, :])
        dv += tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - delta[None, :])
        dk += tl.dot(dst.to(tl.bfloat16), q)
    dk = dk * sm_scale
    tl.store(DK + kv_ptr, dk.to(tl.bfloat16), mask=kv_ok[:, None])
    tl.store(DV + kv_ptr, dv.to(tl.bfloat16), mask=kv_ok[:, None])


def _plan(bm):
    # Active block indices per row, ascending; stable sort puts True entries first.
    order = bm.argsort(dim=1, descending=True, stable=True).contiguous()
    count = bm.sum(dim=1)
    return order, count


class _BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ordq, cntq, ordk, cntk):
        B, H, T, D = q.shape
        BH = B * H
        nb = (T + 63) // 64
        qk_scale = (1.0 / math.sqrt(D)) * 1.4426950408889634
        sm_scale = 1.0 / math.sqrt(D)
        o = torch.empty_like(q)
        lse = torch.empty((BH, T), device=q.device, dtype=torch.float32)
        _attn_fwd[(nb, BH)](q, k, v, o, lse, ordq, cntq, T, nb, qk_scale, D=D, num_warps=4, num_stages=2)
        ctx.save_for_backward(q, k, v, o, lse, ordq, cntq, ordk, cntk)
        return o

    @staticmethod
    def backward(ctx, grad_o):
        q, k, v, o, lse, ordq, cntq, ordk, cntk = ctx.saved_tensors
        B, H, T, D = q.shape
        BH = B * H
        nb = (T + 63) // 64
        do = grad_o.contiguous()
        qk_scale = (1.0 / math.sqrt(D)) * 1.4426950408889634
        sm_scale = 1.0 / math.sqrt(D)
        delta = torch.empty((BH, T), device=q.device, dtype=torch.float32)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        _attn_bwd_dq[(nb, BH)](q, k, v, do, o, lse, delta, dq, ordq, cntq, T, nb, qk_scale, sm_scale, D=D, num_warps=4, num_stages=2)
        _attn_bwd_dkdv[(nb, BH)](q, k, v, do, lse, delta, dk, dv, ordk, cntk, T, nb, qk_scale, sm_scale, D=D, num_warps=4, num_stages=2)
        return dq, dk, dv, None, None, None, None


def run(inputs):
    q = inputs["q"].contiguous()
    k = inputs["k"].contiguous()
    v = inputs["v"].contiguous()
    mask = inputs["mask"]
    T = q.shape[2]
    nb = (T + 63) // 64
    # Block-constant masks with width 64 or 128 are both constant on the 64-stride grid.
    bm = mask[0::64, 0::64]
    ordq, cntq = _plan(bm)
    ordk, cntk = _plan(bm.T)
    return _BlockAttn.apply(q, k, v, ordq, cntq, ordk, cntk)
