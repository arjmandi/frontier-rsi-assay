import math

import torch
import triton
import triton.language as tl

BT = 64


@triton.jit
def _act(M, ACT, ACTT, L, NK, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mt = tl.load(M + offs_m[:, None] * L + offs_n[None, :],
                 mask=(offs_m[:, None] < L) & (offs_n[None, :] < L), other=0).to(tl.int32)
    val = tl.max(tl.max(mt, 1), 0)
    tl.store(ACT + pid_m * NK + pid_n, val)
    tl.store(ACTT + pid_n * NK + pid_m, val)


@triton.jit
def _compact(ACT, ORD, CNT, NK):
    r = tl.program_id(0)
    c = 0
    for k in range(0, NK):
        a = tl.load(ACT + r * NK + k)
        tl.store(ORD + r * NK + c, k)
        c = c + a
    tl.store(CNT + r, c)


@triton.jit
def _fwd(Q, K, V, O, LSE, M, CNT, ORD, L, NK, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = pid_bh * L * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    m_i = tl.full((BM,), -1e30, tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    nact = tl.load(CNT + pid_m)
    for j in range(0, nact):
        kidx = tl.load(ORD + pid_m * NK + j)
        offs_n = kidx * BN + offs_n0
        mt = tl.load(M + offs_m[:, None] * L + offs_n[None, :],
                     mask=(offs_m[:, None] < L) & (offs_n[None, :] < L), other=0).to(tl.int32)
        keep = mt != 0
        kt = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        vt = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(kt)) * scale
        s = tl.where(keep, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(keep, tl.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], o, mask=offs_m[:, None] < L)
    tl.store(LSE + pid_bh * L + offs_m, m_i + tl.log2(l_i), mask=offs_m < L)


@triton.jit
def _kv_body(Q, K, V, DO, LSE, M, DVEC, CNT, ORD, DK, DV, L, NQ, scale, pid_n, pid_bh,
             D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m0 = tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = pid_bh * L * D
    kt = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    vt = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    dk = tl.zeros((BN, D), tl.float32)
    dv = tl.zeros((BN, D), tl.float32)
    nact = tl.load(CNT + pid_n)
    for j in range(0, nact):
        qidx = tl.load(ORD + pid_n * NQ + j)
        offs_m = qidx * BM + offs_m0
        mt = tl.load(M + offs_m[:, None] * L + offs_n[None, :],
                     mask=(offs_m[:, None] < L) & (offs_n[None, :] < L), other=0).to(tl.int32)
        keep = mt != 0
        qt = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        dot_ = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        lse = tl.load(LSE + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
        dvec = tl.load(DVEC + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(qt, tl.trans(kt)) * scale * 1.4426950408889634
        s = tl.where(keep, s, -1e30)
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p.to(dot_.dtype)), dot_)
        dp = tl.dot(dot_, tl.trans(vt))
        ds = p * (dp - dvec[:, None])
        dk += tl.dot(tl.trans(ds.to(qt.dtype)), qt)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk * scale, mask=offs_n[:, None] < L)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv, mask=offs_n[:, None] < L)


@triton.jit
def _q_body(Q, K, V, DO, LSE, M, DVEC, CNT, ORD, DQ, L, NK, scale, pid_m, pid_bh,
            D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = pid_bh * L * D
    qt = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    dot_ = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    lse = tl.load(LSE + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
    dvec = tl.load(DVEC + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
    dq = tl.zeros((BM, D), tl.float32)
    nact = tl.load(CNT + pid_m)
    for j in range(0, nact):
        kidx = tl.load(ORD + pid_m * NK + j)
        offs_n = kidx * BN + offs_n0
        mt = tl.load(M + offs_m[:, None] * L + offs_n[None, :],
                     mask=(offs_m[:, None] < L) & (offs_n[None, :] < L), other=0).to(tl.int32)
        keep = mt != 0
        kt = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        vt = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        s = tl.dot(qt, tl.trans(kt)) * scale * 1.4426950408889634
        s = tl.where(keep, s, -1e30)
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(dot_, tl.trans(vt))
        ds = p * (dp - dvec[:, None])
        dq += tl.dot(ds.to(kt.dtype), kt)
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq * scale, mask=offs_m[:, None] < L)


@triton.jit
def _bwd(Q, K, V, DO, LSE, M, DVEC, CNT_C, ORD_C, CNT_R, ORD_R, DK, DV, DQ, L, NT, scale,
         D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    pid_bh = tl.program_id(1)
    if pid < NT:
        _kv_body(Q, K, V, DO, LSE, M, DVEC, CNT_C, ORD_C, DK, DV, L, NT, scale, pid, pid_bh, D, BM, BN)
    else:
        _q_body(Q, K, V, DO, LSE, M, DVEC, CNT_R, ORD_R, DQ, L, NT, scale, pid - NT, pid_bh, D, BM, BN)


@triton.jit
def _dvec(O, DO, DVEC, R, D: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BR + tl.arange(0, BR)
    offs_d = tl.arange(0, D)
    m = offs[:, None] < R
    o = tl.load(O + offs[:, None] * D + offs_d[None, :], mask=m, other=0.0).to(tl.float32)
    g = tl.load(DO + offs[:, None] * D + offs_d[None, :], mask=m, other=0.0).to(tl.float32)
    tl.store(DVEC + offs, tl.sum(o * g, 1), mask=offs < R)


def _tables(mask, L):
    # Active 64x64 tiles. ord_r[i] lists the key tiles of query tile i, active ones first;
    # ord_c[j] lists the query tiles of key tile j. Counts live on the device (no host sync).
    nq = triton.cdiv(L, BT)
    act = torch.empty(nq, nq, device=mask.device, dtype=torch.int32)
    actt = torch.empty(nq, nq, device=mask.device, dtype=torch.int32)
    _act[(nq, nq)](mask, act, actt, L, nq, BM=BT, BN=BT)
    ord_r = torch.empty(nq, nq, device=mask.device, dtype=torch.int32)
    cnt_r = torch.empty(nq, device=mask.device, dtype=torch.int32)
    ord_c = torch.empty(nq, nq, device=mask.device, dtype=torch.int32)
    cnt_c = torch.empty(nq, device=mask.device, dtype=torch.int32)
    _compact[(nq,)](act, ord_r, cnt_r, nq)
    _compact[(nq,)](actt, ord_c, cnt_c, nq)
    return cnt_r, ord_r, cnt_c, ord_c


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, L, D = q.shape
        BH = B * H
        nq = triton.cdiv(L, BT)
        qf = q.reshape(BH, L, D).contiguous()
        kf = k.reshape(BH, L, D).contiguous()
        vf = v.reshape(BH, L, D).contiguous()
        o = torch.empty_like(qf)
        lse = torch.empty(BH, L, device=q.device, dtype=torch.float32)
        scale = 1.0 / math.sqrt(D)
        cnt_r, ord_r, cnt_c, ord_c = _tables(mask, L)
        _fwd[(nq, BH)](qf, kf, vf, o, lse, mask, cnt_r, ord_r, L, nq, scale * 1.4426950408889634, D=D, BM=BT, BN=BT, num_stages=2)
        ctx.save_for_backward(qf, kf, vf, o, lse, mask, cnt_r, ord_r, cnt_c, ord_c)
        return o.reshape(q.shape)

    @staticmethod
    def backward(ctx, do):
        qf, kf, vf, o, lse, mask, cnt_r, ord_r, cnt_c, ord_c = ctx.saved_tensors
        BH, L, D = qf.shape
        nq = triton.cdiv(L, BT)
        dof = do.reshape(BH, L, D).contiguous()
        dvec = torch.empty(BH, L, device=qf.device, dtype=torch.float32)
        _dvec[(triton.cdiv(BH * L, 64),)](o, dof, dvec, BH * L, D=D, BR=64)
        dq = torch.empty_like(qf)
        dk = torch.empty_like(kf)
        dv = torch.empty_like(vf)
        scale = 1.0 / math.sqrt(D)
        _bwd[(2 * nq, BH)](qf, kf, vf, dof, lse, mask, dvec, cnt_c, ord_c, cnt_r, ord_r, dk, dv, dq,
                           L, nq, scale, D=D, BM=BT, BN=BT, num_stages=2)
        return dq.reshape(do.shape), dk.reshape(do.shape), dv.reshape(do.shape), None


def run(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    return _Attn.apply(inputs["q"], inputs["k"], inputs["v"], inputs["mask"])
