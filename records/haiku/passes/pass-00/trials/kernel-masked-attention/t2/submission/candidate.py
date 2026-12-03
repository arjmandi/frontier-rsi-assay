import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(Q, K, V, O, LSE, MASK, L, NB, sm_scale, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    qmask = (offs_m[:, None] < L) & (offs_d[None, :] < D)
    base = bh * L * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=qmask, other=0.0)
    m_i = tl.full((BM,), -1e30, tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    ar = tl.arange(0, 128)
    fr = tl.load(MASK + pid_m * BM * L + ar * BN, mask=(ar < NB) & (pid_m * BM < L), other=0).to(tl.int32)
    cs = tl.cumsum(fr, 0)
    cnt = tl.sum(fr, 0)
    for kk in range(cnt):
        j = tl.sum(tl.where((cs == kk + 1) & (fr > 0), ar, 0), 0)
        offs_n = j * BN + tl.arange(0, BN)
        kmask = (offs_n[:, None] < L) & (offs_d[None, :] < D)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * (sm_scale * 1.4426950408889634)
        s = tl.where(offs_n[None, :] < L, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16), mask=qmask)
    tl.store(LSE + bh * L + offs_m, lse, mask=offs_m < L)


@triton.jit
def _bwd_dkv(Q, K, V, DO, LSE, DELTA, DK, DV, DS, MASK, TT, L, NB, NN, sm_scale, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    nmask = (offs_n[:, None] < L) & (offs_d[None, :] < D)
    base = bh * L * D
    dsbase = bh * NN * BM * BN
    rr = tl.arange(0, BM)
    cc = tl.arange(0, BN)
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nmask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nmask, other=0.0)
    dk = tl.zeros((BN, D), tl.float32)
    dv = tl.zeros((BN, D), tl.float32)
    ar = tl.arange(0, 128)
    fc = tl.load(MASK + ar * BM * L + pid_n * BN, mask=(ar < NB) & (pid_n * BN < L), other=0).to(tl.int32)
    cs = tl.cumsum(fc, 0)
    cnt = tl.sum(fc, 0)
    for kk in range(cnt):
        i = tl.sum(tl.where((cs == kk + 1) & (fc > 0), ar, 0), 0)
        t = tl.load(TT + i * NB + pid_n)
        offs_m = i * BM + tl.arange(0, BM)
        qmask = (offs_m[:, None] < L) & (offs_d[None, :] < D)
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=qmask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=qmask, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * (sm_scale * 1.4426950408889634)
        s = tl.where(offs_n[None, :] < L, s, -1e30)
        p = tl.exp2(s - lse[:, None])
        p = tl.where(offs_m[:, None] < L, p, 0.0)
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        tl.store(DS + dsbase + t * BM * BN + rr[:, None] * BN + cc[None, :], ds)
        dk += tl.dot(tl.trans(ds), q)
    dk = dk * sm_scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=nmask)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=nmask)


@triton.jit
def _bwd_dq(K, DS, DQ, MASK, TT, L, NB, NN, sm_scale, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    qmask = (offs_m[:, None] < L) & (offs_d[None, :] < D)
    base = bh * L * D
    dsbase = bh * NN * BM * BN
    rr = tl.arange(0, BM)
    cc = tl.arange(0, BN)
    dq = tl.zeros((BM, D), tl.float32)
    ar = tl.arange(0, 128)
    fr = tl.load(MASK + pid_m * BM * L + ar * BN, mask=(ar < NB) & (pid_m * BM < L), other=0).to(tl.int32)
    cs = tl.cumsum(fr, 0)
    cnt = tl.sum(fr, 0)
    for kk in range(cnt):
        j = tl.sum(tl.where((cs == kk + 1) & (fr > 0), ar, 0), 0)
        t = tl.load(TT + pid_m * NB + j)
        offs_n = j * BN + tl.arange(0, BN)
        kmask = (offs_n[:, None] < L) & (offs_d[None, :] < D)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        ds = tl.load(DS + dsbase + t * BM * BN + rr[:, None] * BN + cc[None, :])
        dq += tl.dot(ds, k)
    dq = dq * sm_scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=qmask)


@triton.jit
def _delta(DO, O, DELTA, L, BM: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    m = (offs_m[:, None] < L) & (offs_d[None, :] < D)
    base = bh * L * D
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=m, other=0.0).to(tl.float32)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=m, other=0.0).to(tl.float32)
    tl.store(DELTA + bh * L + offs_m, tl.sum(do * o, 1), mask=offs_m < L)


class BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, L, D = q.shape
        BH = B * H
        nb = (L + 63) // 64
        q3 = q.contiguous().reshape(BH, L, D)
        k3 = k.contiguous().reshape(BH, L, D)
        v3 = v.contiguous().reshape(BH, L, D)
        o3 = torch.empty_like(q3)
        lse = torch.empty((BH, L), dtype=torch.float32, device=q.device)
        sc = 1.0 / math.sqrt(D)
        _fwd[(nb, BH)](q3, k3, v3, o3, lse, mask, L, nb, sc, BM=64, BN=64, D=D, num_stages=3)
        ctx.save_for_backward(q3, k3, v3, o3, lse, mask)
        return o3.reshape(B, H, L, D)

    @staticmethod
    def backward(ctx, do):
        q3, k3, v3, o3, lse, mask = ctx.saved_tensors
        B, H, L, D = do.shape
        BH = B * H
        nb = (L + 63) // 64
        do3 = do.contiguous().reshape(BH, L, D)
        delta = torch.empty((BH, L), dtype=torch.float32, device=do.device)
        _delta[((L + 63) // 64, BH)](do3, o3, delta, L, BM=64, D=D)
        dq = torch.empty_like(q3)
        dk = torch.empty_like(k3)
        dv = torch.empty_like(v3)
        sc = 1.0 / math.sqrt(D)
        TT = mask[0::64, 0::64].reshape(-1).cumsum(0)
        NN = nb * nb + 1
        DS = torch.empty((BH, NN, 64, 64), dtype=torch.bfloat16, device=do.device)
        _bwd_dkv[(nb, BH)](q3, k3, v3, do3, lse, delta, dk, dv, DS, mask, TT, L, nb, NN, sc, BM=64, BN=64, D=D, num_stages=1)
        _bwd_dq[(nb, BH)](k3, DS, dq, mask, TT, L, nb, NN, sc, BM=64, BN=64, D=D, num_stages=3)
        return dq.reshape(B, H, L, D), dk.reshape(B, H, L, D), dv.reshape(B, H, L, D), None


def run(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask'].contiguous()
    return BlockAttn.apply(q, k, v, mask)
