import math

import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd(Q, K, V, O, LSE, sm_scale_log2, SEQ, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * SEQ * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    for start_n in range(0, (pid_m + 1) * BM, BN):
        cols = start_n + offs_n
        k = tl.load(K + base + cols[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * sm_scale_log2
        s = tl.where(offs_m[:, None] >= cols[None, :], s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + cols[:, None] * D + offs_d[None, :])
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16))
    tl.store(LSE + bh * SEQ + offs_m, m_i + tl.log2(l_i))


@triton.jit
def _attn_bwd_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV, sm_scale, sm_scale_log2, SEQ, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * SEQ * D
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
    dk = tl.zeros([BN, D], dtype=tl.float32)
    dv = tl.zeros([BN, D], dtype=tl.float32)
    for start_m in range(pid_n * BN, SEQ, BM):
        rows = start_m + offs_m
        q = tl.load(Q + base + rows[:, None] * D + offs_d[None, :])
        do = tl.load(DO + base + rows[:, None] * D + offs_d[None, :])
        lse = tl.load(LSE + bh * SEQ + rows)
        delta = tl.load(DELTA + bh * SEQ + rows)
        st = tl.dot(k, tl.trans(q)) * sm_scale_log2
        pt = tl.where(offs_n[:, None] <= rows[None, :], tl.exp2(st - lse[None, :]), 0.0)
        dv += tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - delta[None, :]) * sm_scale
        dk += tl.dot(dst.to(tl.bfloat16), q)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16))
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16))


@triton.jit
def _attn_bwd_dq(Q, K, V, DO, O, LSE, DELTA, DQ, sm_scale, sm_scale_log2, SEQ, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * SEQ * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
    ov = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :]).to(tl.float32)
    lse = tl.load(LSE + bh * SEQ + offs_m)
    delta = tl.sum(do.to(tl.float32) * ov, 1)
    tl.store(DELTA + bh * SEQ + offs_m, delta)
    dq = tl.zeros([BM, D], dtype=tl.float32)
    for start_n in range(0, (pid_m + 1) * BM, BN):
        cols = start_n + offs_n
        k = tl.load(K + base + cols[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + cols[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.where(offs_m[:, None] >= cols[None, :], tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None]) * sm_scale
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16))


BM = 64
BN = 64
NW = 4


@triton.jit
def _attn_delta(DO, O, DELTA, SEQ, D: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * SEQ * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :]).to(tl.float32)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :]).to(tl.float32)
    tl.store(DELTA + bh * SEQ + offs_m, tl.sum(do * o, 1))


def _pad(x, n, L, Lp, d):
    if Lp == L:
        return x.reshape(n, L, d).contiguous()
    out = x.new_zeros(n, Lp, d)
    out[:, :L, :] = x.reshape(n, L, d)
    return out


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        b, h, L, d = q.shape
        n = b * h
        Lp = ((L + BM - 1) // BM) * BM
        qp = _pad(q, n, L, Lp, d)
        kp = _pad(k, n, L, Lp, d)
        vp = _pad(v, n, L, Lp, d)
        o = torch.empty_like(qp)
        lse = torch.empty((n, Lp), device=q.device, dtype=torch.float32)
        scale = 1.0 / math.sqrt(d)
        _attn_fwd[(Lp // BM, n)](qp, kp, vp, o, lse, scale * 1.4426950408889634, Lp, D=d, BM=BM, BN=BN, num_warps=NW, num_stages=(3 if d == 64 else 2))
        ctx.save_for_backward(qp, kp, vp, o, lse)
        return o[:, :L, :].reshape(b, h, L, d)

    @staticmethod
    def backward(ctx, do):
        qp, kp, vp, o, lse = ctx.saved_tensors
        b, h, L, d = do.shape
        n = b * h
        Lp = qp.shape[1]
        dop = _pad(do, n, L, Lp, d)
        delta = torch.empty((n, Lp), device=do.device, dtype=torch.float32)
        delta = torch.empty((n, Lp), device=do.device, dtype=torch.float32)
        dk = torch.empty_like(qp)
        dv = torch.empty_like(qp)
        dq = torch.empty_like(qp)
        scale = 1.0 / math.sqrt(d)
        l2 = scale * 1.4426950408889634
        ns = 3 if d == 64 else 2
        _attn_bwd_dq[(Lp // BM, n)](qp, kp, vp, dop, o, lse, delta, dq, scale, l2, Lp, D=d, BM=BM, BN=BN, num_warps=NW, num_stages=ns)
        _attn_bwd_dkdv[(Lp // BN, n)](qp, kp, vp, dop, lse, delta, dk, dv, scale, l2, Lp, D=d, BM=BM, BN=BN, num_warps=NW, num_stages=ns)
        return (dq[:, :L, :].reshape(b, h, L, d), dk[:, :L, :].reshape(b, h, L, d), dv[:, :L, :].reshape(b, h, L, d))


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    return _Attn.apply(inputs["q"], inputs["k"], inputs["v"])
