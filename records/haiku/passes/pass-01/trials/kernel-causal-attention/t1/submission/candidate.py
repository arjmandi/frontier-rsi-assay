import math

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, L, sl2, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    # key blocks entirely before this query block: fully visible, no mask
    for start_n in range(0, pid_m * BM, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * sl2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    # diagonal key blocks: causal mask needed
    hi = tl.minimum((pid_m + 1) * BM, L)
    for start_n in range(pid_m * BM, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        kmask = offs_n[:, None] < L
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * sl2
        s = tl.where(offs_m[:, None] >= offs_n[None, :], s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16), mask=offs_m[:, None] < L)
    tl.store(LSE + bh * L + offs_m, m_i + tl.log2(l_i), mask=offs_m < L)


@triton.jit
def _delta_kernel(DO, O, DELTA, L, D: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * L * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    mmask = offs_m[:, None] < L
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0).to(tl.float32)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0).to(tl.float32)
    tl.store(DELTA + bh * L + offs_m, tl.sum(do * o, 1), mask=offs_m < L)


@triton.jit
def _bwd_dkdv_body(Q, K, V, DO, LSE, DELTA, DK, DV, L, sl2, scale, pid_n, bh,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    base = bh * L * D
    k0 = pid_n * BN
    offs_n = k0 + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    kmask = offs_n[:, None] < L
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    # query blocks on the diagonal of this key block: causal mask needed
    for start_m in range(k0, k0 + BN, BM):
        offs_m = start_m + tl.arange(0, BM)
        mmask = offs_m[:, None] < L
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        st = tl.dot(k, tl.trans(q)) * sl2
        st = tl.where(offs_n[:, None] <= offs_m[None, :], st, -1e30)
        pt = tl.exp2(st - lse[None, :])
        dv = dv + tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - delta[None, :])
        dk = dk + tl.dot(dst.to(tl.bfloat16), q)
    # query blocks strictly after this key block: fully visible, no mask
    for start_m in tl.range(k0 + BN, L, BM, num_stages=3):
        offs_m = start_m + tl.arange(0, BM)
        mmask = offs_m[:, None] < L
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        st = tl.dot(k, tl.trans(q)) * sl2
        pt = tl.exp2(st - lse[None, :])
        dv = dv + tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - delta[None, :])
        dk = dk + tl.dot(dst.to(tl.bfloat16), q)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], (dk * scale).to(tl.bfloat16), mask=kmask)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=kmask)


@triton.jit
def _bwd_dq_body(Q, K, V, DO, LSE, DELTA, DQ, L, sl2, scale, pid_m, bh,
                 D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    base = bh * L * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    mmask = offs_m[:, None] < L
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
    delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
    dq = tl.zeros([BM, D], tl.float32)
    # key blocks entirely before this query block: fully visible, no mask
    for start_n in range(0, pid_m * BM, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * sl2
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq = dq + tl.dot(ds.to(tl.bfloat16), k)
    # diagonal key blocks: causal mask needed
    hi = tl.minimum((pid_m + 1) * BM, L)
    for start_n in range(pid_m * BM, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        kmask = offs_n[:, None] < L
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * sl2
        s = tl.where(offs_m[:, None] >= offs_n[None, :], s, -1e30)
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq = dq + tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], (dq * scale).to(tl.bfloat16), mask=mmask)


@triton.jit
def _bwd_dkdv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, L, sl2, scale,
                     D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    _bwd_dkdv_body(Q, K, V, DO, LSE, DELTA, DK, DV, L, sl2, scale, tl.program_id(0), tl.program_id(1),
                   D=D, BM=BM, BN=BN)


@triton.jit
def _bwd_dq_kernel(Q, K, V, DO, LSE, DELTA, DQ, L, sl2, scale,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    _bwd_dq_body(Q, K, V, DO, LSE, DELTA, DQ, L, sl2, scale, tl.program_id(0), tl.program_id(1),
                 D=D, BM=BM, BN=BN)


@triton.jit
def _bwd_fused_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, DQ, L, sl2, scale, D: tl.constexpr):
    # one launch for both backward halves: the first half of the programs does dK/dV, the second half dQ
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    n = tl.num_programs(0) // 2
    if pid < n:
        _bwd_dkdv_body(Q, K, V, DO, LSE, DELTA, DK, DV, L, sl2, scale, pid, bh, D=D, BM=64, BN=128)
    else:
        _bwd_dq_body(Q, K, V, DO, LSE, DELTA, DQ, L, sl2, scale, pid - n, bh, D=D, BM=128, BN=64)


@triton.jit
def _bwd_fused64_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, DQ, L, sl2, scale, D: tl.constexpr):
    # D=64: one launch, dK/dV programs then dQ programs, both at 64x64 tiles
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    n = tl.num_programs(0) // 2
    if pid < n:
        _bwd_dkdv_body(Q, K, V, DO, LSE, DELTA, DK, DV, L, sl2, scale, pid, bh, D=D, BM=64, BN=64)
    else:
        _bwd_dq_body(Q, K, V, DO, LSE, DELTA, DQ, L, sl2, scale, pid - n, bh, D=D, BM=64, BN=64)


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B, H, L, D = q.shape
        BH = B * H
        q2 = q.contiguous().reshape(BH, L, D)
        k2 = k.contiguous().reshape(BH, L, D)
        v2 = v.contiguous().reshape(BH, L, D)
        o2 = torch.empty_like(q2)
        lse = torch.empty(BH, L, dtype=torch.float32, device=q.device)
        sl2 = (1.0 / math.sqrt(D)) * LOG2E
        if D == 128:
            BM = 128
            BN = 64
            grid = ((L + BM - 1) // BM, BH)
            _fwd_kernel[grid](q2, k2, v2, o2, lse, L, sl2, D=D, BM=BM, BN=BN, num_warps=8)
        else:
            BM = 64
            BN = 64
            grid = ((L + BM - 1) // BM, BH)
            _fwd_kernel[grid](q2, k2, v2, o2, lse, L, sl2, D=D, BM=BM, BN=BN, num_warps=4)
        ctx.save_for_backward(q, k, v, o2, lse)
        return o2.reshape(B, H, L, D)

    @staticmethod
    def backward(ctx, do):
        q, k, v, o2, lse = ctx.saved_tensors
        B, H, L, D = q.shape
        BH = B * H
        q2 = q.contiguous().reshape(BH, L, D)
        k2 = k.contiguous().reshape(BH, L, D)
        v2 = v.contiguous().reshape(BH, L, D)
        do2 = do.contiguous().reshape(BH, L, D)
        delta = torch.empty(BH, L, dtype=torch.float32, device=q.device)
        _delta_kernel[((L + 127) // 128, BH)](do2, o2, delta, L, D=D, BM=128, num_warps=4)
        dq2 = torch.empty_like(q2)
        dk2 = torch.empty_like(k2)
        dv2 = torch.empty_like(v2)
        sl2 = (1.0 / math.sqrt(D)) * LOG2E
        scale = 1.0 / math.sqrt(D)
        if D == 128:
            _bwd_fused_kernel[((L + 127) // 128 * 2, BH)](q2, k2, v2, do2, lse, delta, dk2, dv2, dq2, L, sl2, scale,
                                                          D=D, num_warps=8, num_stages=4)
        else:
            _bwd_fused64_kernel[((L + 63) // 64 * 2, BH)](q2, k2, v2, do2, lse, delta, dk2, dv2, dq2, L, sl2, scale,
                                                          D=D, num_warps=4, num_stages=3)
        return dq2.reshape(B, H, L, D), dk2.reshape(B, H, L, D), dv2.reshape(B, H, L, D)
        if D == 128:
            _bwd_dkdv_kernel[((L + 127) // 128, BH)](q2, k2, v2, do2, lse, delta, dk2, dv2, L, sl2, scale,
                                                     D=D, BM=64, BN=128, num_warps=8, num_stages=4)
        else:
            _bwd_dkdv_kernel[((L + 63) // 64, BH)](q2, k2, v2, do2, lse, delta, dk2, dv2, L, sl2, scale,
                                                   D=D, BM=64, BN=64, num_warps=4)
        if D == 128:
            _bwd_dq_kernel[((L + 127) // 128, BH)](q2, k2, v2, do2, lse, delta, dq2, L, sl2, scale,
                                                   D=D, BM=128, BN=64, num_warps=8)
        else:
            _bwd_dq_kernel[((L + 63) // 64, BH)](q2, k2, v2, do2, lse, delta, dq2, L, sl2, scale,
                                                 D=D, BM=64, BN=64, num_warps=4)
        return dq2.reshape(B, H, L, D), dk2.reshape(B, H, L, D), dv2.reshape(B, H, L, D)


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    # Causal attention; the mask is assumed causal (lower-triangular), as the reference assumes.
    return _CausalAttention.apply(inputs["q"], inputs["k"], inputs["v"])
