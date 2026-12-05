import math
import torch
import triton
import triton.language as tl

# Tile configuration shared by every kernel (the block plan is built at this granularity).
BM = 64
BN = 64
NW = 4
NS = 2
LOG2E = 1.4426950408889634


@triton.jit
def act_kernel(M, ACT, T, NBN, BM: tl.constexpr, BN: tl.constexpr):
    bi = tl.program_id(0)
    bj = tl.program_id(1)
    r = bi * BM + tl.arange(0, BM)
    c = bj * BN + tl.arange(0, BN)
    ok = (r[:, None] < T) & (c[None, :] < T)
    x = tl.load(M + r[:, None] * T + c[None, :], mask=ok, other=0)
    cnt = tl.sum(tl.sum(x.to(tl.int32), 1), 0)
    tl.store(ACT + bi * NBN + bj, cnt)


@triton.jit
def delta_kernel(G, O, DL, T, TP, D: tl.constexpr, BR: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BR + tl.arange(0, BR)
    offs_d = tl.arange(0, D)
    ok = offs_m < T
    base = bh.to(tl.int64) * T * D
    g = tl.load(G + base + offs_m[:, None] * D + offs_d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
    tl.store(DL + bh * TP + offs_m, tl.sum(g * o, 1), mask=ok)


@triton.jit
def fwd_kernel(Q, K, V, O, L, M, IDX, CNT, T, TP, NB, qk_scale,
               D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < T
    base = bh.to(tl.int64) * T * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    m_i = tl.full([BM], -1.0e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(CNT + pid_m)
    for p in range(0, cnt):
        j = tl.load(IDX + pid_m * NB + p)
        offs_n = j * BN + offs_n0
        kv_ok = offs_n < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        allowed = tl.load(M + offs_m[:, None] * T + offs_n[None, :], mask=row_ok[:, None] & kv_ok[None, :], other=0) != 0
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(allowed, s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        pr = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(pr, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        acc = acc + tl.dot(pr.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=row_ok[:, None])
    tl.store(L + bh * TP + offs_m, m_i + tl.log2(l_i), mask=row_ok)


@triton.jit
def bwd_dkdv_kernel(Q, K, V, DO, L, DL, M, IDX, CNT, DK, DV, T, TP, NB, qk_scale, sm_scale,
                    D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    offs_m0 = tl.arange(0, BM)
    kv_ok = offs_n < T
    base = bh.to(tl.int64) * T * D
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    cnt = tl.load(CNT + pid_n)
    for p in range(0, cnt):
        i = tl.load(IDX + pid_n * NB + p)
        offs_m = i * BM + offs_m0
        m_ok = offs_m < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=m_ok[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=m_ok[:, None], other=0.0)
        lse = tl.load(L + bh * TP + offs_m)
        dl = tl.load(DL + bh * TP + offs_m)
        allowed = tl.load(M + offs_m[:, None] * T + offs_n[None, :], mask=m_ok[:, None] & kv_ok[None, :], other=0) != 0
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(allowed, s, -1.0e30)
        pr = tl.exp2(s - lse[:, None])
        dv = dv + tl.dot(tl.trans(pr.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = pr * (dp - dl[:, None])
        dk = dk + tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    dk = dk * sm_scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=kv_ok[:, None])
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=kv_ok[:, None])


@triton.jit
def bwd_dq_kernel(Q, K, V, DO, L, DL, M, IDX, CNT, DQ, T, TP, NB, qk_scale, sm_scale,
                  D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    m_ok = offs_m < T
    base = bh.to(tl.int64) * T * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=m_ok[:, None], other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=m_ok[:, None], other=0.0)
    lse = tl.load(L + bh * TP + offs_m)
    dl = tl.load(DL + bh * TP + offs_m)
    dq = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(CNT + pid_m)
    for p in range(0, cnt):
        j = tl.load(IDX + pid_m * NB + p)
        offs_n = j * BN + offs_n0
        kv_ok = offs_n < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        allowed = tl.load(M + offs_m[:, None] * T + offs_n[None, :], mask=m_ok[:, None] & kv_ok[None, :], other=0) != 0
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(allowed, s, -1.0e30)
        pr = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = pr * (dp - dl[:, None])
        dq = dq + tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm_scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=m_ok[:, None])


def pad_last(x, dp):
    if x.shape[-1] == dp:
        return x.contiguous()
    z = torch.zeros(x.shape[:-1] + (dp - x.shape[-1],), dtype=x.dtype, device=x.device)
    return torch.cat([x, z], dim=-1).contiguous()


def head_pad(d):
    dp = 16
    while dp < d:
        dp = dp * 2
    return dp


def block_plan(act):
    # Active block indices for each row, first in ascending order; counts per row.
    idx = (~act).to(torch.int32).sort(dim=1, stable=True).indices.to(torch.int32)
    cnt = act.sum(dim=1, dtype=torch.int32)
    return idx, cnt


class Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, kidx, kcnt, tidx, tcnt):
        B, H, T, D = q.shape
        Dp = head_pad(D)
        nbm = (T + BM - 1) // BM
        nbn = (T + BN - 1) // BN
        Tp = nbm * BM
        BH = B * H
        q2 = pad_last(q, Dp).reshape(BH, T, Dp)
        k2 = pad_last(k, Dp).reshape(BH, T, Dp)
        v2 = pad_last(v, Dp).reshape(BH, T, Dp)
        o2 = torch.empty((BH, T, Dp), dtype=torch.bfloat16, device=q.device)
        lse = torch.zeros((BH, Tp), dtype=torch.float32, device=q.device)
        qk_scale = LOG2E / math.sqrt(D)
        fwd_kernel[(nbm, BH)](q2, k2, v2, o2, lse, mask, kidx, kcnt, T, Tp, nbn, qk_scale,
                              Dp, BM, BN, num_warps=NW, num_stages=NS)
        ctx.save_for_backward(q2, k2, v2, o2, lse, mask, kidx, kcnt, tidx, tcnt, q)
        o = o2.reshape(B, H, T, Dp)
        if Dp != D:
            o = o[..., :D].contiguous()
        return o

    @staticmethod
    def backward(ctx, grad_o):
        q2, k2, v2, o2, lse, mask, kidx, kcnt, tidx, tcnt, q = ctx.saved_tensors
        B, H, T, D = q.shape
        Dp = q2.shape[-1]
        nbm = (T + BM - 1) // BM
        nbn = (T + BN - 1) // BN
        Tp = nbm * BM
        BH = B * H
        g2 = pad_last(grad_o.to(torch.bfloat16), Dp).reshape(BH, T, Dp)
        dl = torch.zeros((BH, Tp), dtype=torch.float32, device=q.device)
        delta_kernel[((T + 63) // 64, BH)](g2, o2, dl, T, Tp, Dp, 64, num_warps=4)
        dk2 = torch.empty_like(q2)
        dv2 = torch.empty_like(q2)
        dq2 = torch.empty_like(q2)
        scale = 1.0 / math.sqrt(D)
        qk_scale = LOG2E * scale
        bwd_dkdv_kernel[(nbn, BH)](q2, k2, v2, g2, lse, dl, mask, tidx, tcnt, dk2, dv2, T, Tp, nbm,
                                   qk_scale, scale, Dp, BM, BN, num_warps=NW, num_stages=NS)
        bwd_dq_kernel[(nbm, BH)](q2, k2, v2, g2, lse, dl, mask, kidx, kcnt, dq2, T, Tp, nbn,
                                 qk_scale, scale, Dp, BM, BN, num_warps=NW, num_stages=NS)
        dq = dq2.reshape(B, H, T, Dp)
        dk = dk2.reshape(B, H, T, Dp)
        dv = dv2.reshape(B, H, T, Dp)
        if Dp != D:
            dq = dq[..., :D].contiguous()
            dk = dk[..., :D].contiguous()
            dv = dv[..., :D].contiguous()
        return dq, dk, dv, None, None, None, None, None


def run(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    q = inputs["q"]
    k = inputs["k"]
    v = inputs["v"]
    mask = inputs["mask"].to(torch.bool).contiguous()
    T = q.shape[2]
    nbm = (T + BM - 1) // BM
    nbn = (T + BN - 1) // BN
    counts = torch.zeros((nbm, nbn), dtype=torch.int32, device=q.device)
    act_kernel[(nbm, nbn)](mask.view(torch.int8), counts, T, nbn, BM, BN, num_warps=4)
    act = counts > 0
    kidx, kcnt = block_plan(act)
    tidx, tcnt = block_plan(act.T.contiguous())
    out = Attn.apply(q, k, v, mask.view(torch.int8), kidx, kcnt, tidx, tcnt)
    return out.to(q.dtype)
