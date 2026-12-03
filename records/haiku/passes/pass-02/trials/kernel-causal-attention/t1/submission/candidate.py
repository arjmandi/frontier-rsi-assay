import math
import torch
from torch.nn import functional as F
import triton
import triton.language as tl


@triton.jit
def _fwd(Q, K, V, O, L, S, qk_scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * S * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    mrow = offs_m < S
    qp = tl.make_block_ptr(Q + base, (S, D), (D, 1), (pid_m * BM, 0), (BM, D), (1, 0))
    q = tl.load(qp, boundary_check=(0,), padding_option='zero')
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    kp = tl.make_block_ptr(K + base, (S, D), (D, 1), (0, 0), (BN, D), (1, 0))
    vp = tl.make_block_ptr(V + base, (S, D), (D, 1), (0, 0), (BN, D), (1, 0))
    for start_n in range(0, pid_m * BM, BN):
        k = tl.load(kp)
        v = tl.load(vp)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        kp = tl.advance(kp, (BN, 0))
        vp = tl.advance(vp, (BN, 0))
    end = tl.minimum((pid_m + 1) * BM, S)
    for start_n in range(pid_m * BM, end, BN):
        offs_n = start_n + tl.arange(0, BN)
        nrow = offs_n < S
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nrow[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nrow[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & nrow[None, :]
        s = tl.where(valid, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=mrow[:, None])
    tl.store(L + bh * S + offs_m, lse, mask=mrow)


@triton.jit
def _delta(O, DO, DL, S, D: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * S * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    mrow = offs_m < S
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0).to(tl.float32)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0).to(tl.float32)
    tl.store(DL + bh * S + offs_m, tl.sum(o * do, 1), mask=mrow)


@triton.jit
def _bwd_dkdv(Q, K, V, DO, L, DL, DK, DV, S, qk_scale, sm_scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * S * D
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    nrow = offs_n < S
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nrow[:, None], other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nrow[:, None], other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    for start_m in range(pid_n * BN, pid_n * BN + BN, BM):
        offs_m = start_m + tl.arange(0, BM)
        mrow = offs_m < S
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
        lse = tl.load(L + bh * S + offs_m, mask=mrow, other=0.0)
        dl = tl.load(DL + bh * S + offs_m, mask=mrow, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & mrow[:, None] & nrow[None, :]
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    for start_m in range(pid_n * BN + BN, S, BM):
        offs_m = start_m + tl.arange(0, BM)
        mrow = offs_m < S
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
        lse = tl.load(L + bh * S + offs_m, mask=mrow, other=0.0)
        dl = tl.load(DL + bh * S + offs_m, mask=mrow, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.where(mrow[:, None], tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    dk = dk * sm_scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=nrow[:, None])
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=nrow[:, None])


@triton.jit
def _bwd_dq(Q, K, V, O, DO, L, DL, DQ, S, qk_scale, sm_scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * S * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    mrow = offs_m < S
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
    lse = tl.load(L + bh * S + offs_m, mask=mrow, other=0.0)
    dl = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DL + bh * S + offs_m, dl, mask=mrow)
    dq = tl.zeros([BM, D], tl.float32)
    kp = tl.make_block_ptr(K + base, (S, D), (D, 1), (0, 0), (BN, D), (1, 0))
    vp = tl.make_block_ptr(V + base, (S, D), (D, 1), (0, 0), (BN, D), (1, 0))
    for start_n in range(0, pid_m * BM, BN):
        k = tl.load(kp)
        v = tl.load(vp)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.where(mrow[:, None], tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
        kp = tl.advance(kp, (BN, 0))
        vp = tl.advance(vp, (BN, 0))
    end = tl.minimum((pid_m + 1) * BM, S)
    for start_n in range(pid_m * BM, end, BN):
        offs_n = start_n + tl.arange(0, BN)
        nrow = offs_n < S
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nrow[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nrow[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & mrow[:, None] & nrow[None, :]
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dl[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm_scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=mrow[:, None])


@triton.jit
def _bwd(Q, K, V, DO, L, DL, DK, DV, DQ, S, NB, qk_scale, sm_scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * S * D
    offs_d = tl.arange(0, D)
    if pid < NB:
        offs_n = pid * BN + tl.arange(0, BN)
        nrow = offs_n < S
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nrow[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nrow[:, None], other=0.0)
        dk = tl.zeros([BN, D], tl.float32)
        dv = tl.zeros([BN, D], tl.float32)
        for start_m in range(pid * BN, pid * BN + BN, BM):
            offs_m = start_m + tl.arange(0, BM)
            mrow = offs_m < S
            q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
            do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
            lse = tl.load(L + bh * S + offs_m, mask=mrow, other=0.0)
            dl = tl.load(DL + bh * S + offs_m, mask=mrow, other=0.0)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            valid = (offs_m[:, None] >= offs_n[None, :]) & mrow[:, None] & nrow[None, :]
            p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - dl[:, None])
            dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
        for start_m in range(pid * BN + BN, S, BM):
            offs_m = start_m + tl.arange(0, BM)
            mrow = offs_m < S
            q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
            do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
            lse = tl.load(L + bh * S + offs_m, mask=mrow, other=0.0)
            dl = tl.load(DL + bh * S + offs_m, mask=mrow, other=0.0)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            p = tl.where(mrow[:, None], tl.exp2(s - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - dl[:, None])
            dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
        dk = dk * sm_scale
        tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=nrow[:, None])
        tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=nrow[:, None])
    else:
        pid_m = pid - NB
        offs_m = pid_m * BM + tl.arange(0, BM)
        mrow = offs_m < S
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mrow[:, None], other=0.0)
        lse = tl.load(L + bh * S + offs_m, mask=mrow, other=0.0)
        dl = tl.load(DL + bh * S + offs_m, mask=mrow, other=0.0)
        dq = tl.zeros([BM, D], tl.float32)
        for start_n in range(0, pid_m * BM, BN):
            offs_n = start_n + tl.arange(0, BN)
            k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
            v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
            s = tl.dot(q, tl.trans(k)) * qk_scale
            p = tl.where(mrow[:, None], tl.exp2(s - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - dl[:, None])
            dq += tl.dot(ds.to(tl.bfloat16), k)
        end = tl.minimum((pid_m + 1) * BM, S)
        for start_n in range(pid_m * BM, end, BN):
            offs_n = start_n + tl.arange(0, BN)
            nrow = offs_n < S
            k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nrow[:, None], other=0.0)
            v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nrow[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            valid = (offs_m[:, None] >= offs_n[None, :]) & mrow[:, None] & nrow[None, :]
            p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - dl[:, None])
            dq += tl.dot(ds.to(tl.bfloat16), k)
        dq = dq * sm_scale
        tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=mrow[:, None])


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        BH, S, D = q.shape
        o = torch.empty_like(q)
        lse = torch.empty((BH, S), device=q.device, dtype=torch.float32)
        qk_scale = 1.4426950408889634 / math.sqrt(D)
        if D == 64:
            _fwd[(triton.cdiv(S, 64), BH)](q, k, v, o, lse, S, qk_scale, D=D, BM=64, BN=64, num_warps=4, num_stages=3)
        else:
            _fwd[(triton.cdiv(S, 64), BH)](q, k, v, o, lse, S, qk_scale, D=D, BM=64, BN=64, num_warps=4, num_stages=3)
        ctx.save_for_backward(q, k, v, o, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        BH, S, D = q.shape
        do = do.contiguous()
        delta = torch.empty((BH, S), device=q.device, dtype=torch.float32)
        dk = torch.empty_like(q)
        dv = torch.empty_like(q)
        dq = torch.empty_like(q)
        qk_scale = 1.4426950408889634 / math.sqrt(D)
        sm_scale = 1.0 / math.sqrt(D)
        _bwd_dq[(triton.cdiv(S, 64), BH)](q, k, v, o, do, lse, delta, dq, S, qk_scale, sm_scale, D=D, BM=64, BN=64, num_warps=4, num_stages=(3 if D == 64 else 2))
        _bwd_dkdv[(triton.cdiv(S, 64), BH)](q, k, v, do, lse, delta, dk, dv, S, qk_scale, sm_scale, D=D, BM=64, BN=64, num_warps=4, num_stages=3)
        return dq, dk, dv


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    q = inputs["q"]
    k = inputs["k"]
    v = inputs["v"]
    B, H, S, D = q.shape
    q3 =q.contiguous().reshape(B * H, S, D)
    k3 = k.contiguous().reshape(B * H, S, D)
    v3 = v.contiguous().reshape(B * H, S, D)
    o = _Attn.apply(q3, k3, v3)
    return o.reshape(B, H, S, D)
