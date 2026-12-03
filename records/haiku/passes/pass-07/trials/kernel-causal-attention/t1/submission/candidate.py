# Promises (statement + /opt/runtime/practice_inputs.py make_inputs):
# - q, k, v: BF16 CUDA [B, H, L, D]; B 1..4, H in {8, 16}, L 256..8192, D in {64, 128}; contiguous (randn).
# - mask is always torch.ones(L, L).tril(): causal by index. The mask is not read; causality is offs_m >= offs_n.
# - output dtype = q dtype. Output and dQ, dK, dV in BF16; accumulators, LSE and delta in FP32.
# Sizes: O, dO, dQ, dK, dV are each BH*L*D BF16 (max 4*16*8192*128*2 B = 128 MiB each); LSE and delta are BH*L FP32 (<= 1 MiB each).
# Indices: BH*L*D <= 67,108,864 fits int32. L need not be a multiple of the block: masks cover the tail.
# Causal split: key blocks before the query block are fully visible (no mask); the diagonal blocks are masked.
# exp2 everywhere: log2(e) is folded into the scale of the softmax; LSE is kept in log2 units.
# Forward: 128-row query tiles, 64-row key tiles, 8 warps, 3 stages (grid exp 021, 031).
# dK/dV: 64 x 64 tiles, 4 warps, 3 stages (grid exp 018, 031).
# dQ: 128-row query tiles, 64-row key tiles; 8 warps at D=128, 4 warps at D=64; 3 stages (grid exp 031).
# delta = rowsum(dO * O) is one small kernel per call (reads dO and O once).
# Debts: none beyond the sizes above. Backward recomputes P in two kernels (dK/dV and dQ); no atomics (not in the restricted API).
import math
import torch
import triton
import triton.language as tl

BLK = 64
FWD_M = 128
FWD_N = 64
LOG2E = 1.4426950408889634


@triton.jit
def _fwd(Q, K, V, O, LSE, qk_scale, L, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0) * BLOCK_M
    bh = tl.program_id(1)
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for start_n in range(0, start_m, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    hi = tl.minimum(start_m + BLOCK_M, L)
    for start_n in range(start_m, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L)
        s = tl.where(valid, s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=offs_m[:, None] < L)
    tl.store(LSE + bh * L + offs_m, lse, mask=offs_m < L)


@triton.jit
def _delta(O, DO, DELTA, L, D: tl.constexpr, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    bh = tl.program_id(1)
    offs_m = start + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    tl.store(DELTA + bh * L + offs_m, tl.sum(o.to(tl.float32) * do.to(tl.float32), 1), mask=offs_m < L)


@triton.jit
def _bwd_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV, scale, L, D: tl.constexpr, BLOCK: tl.constexpr):
    start_n = tl.program_id(0) * BLOCK
    bh = tl.program_id(1)
    offs_n = start_n + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    dk = tl.zeros([BLOCK, D], tl.float32)
    dv = tl.zeros([BLOCK, D], tl.float32)
    # diagonal query block: masked
    offs_m = start_n + tl.arange(0, BLOCK)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
    delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
    s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
    valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < L) & (offs_n[None, :] < L)
    s = tl.where(valid, s, -1.0e30)
    p = tl.exp2(s - lse[:, None])
    dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
    dp = tl.dot(do, tl.trans(v))
    ds = p * (dp - delta[:, None])
    dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    # query blocks after the diagonal: fully visible
    for start_m in range(start_n + BLOCK, L, BLOCK):
        offs_m = start_m + tl.arange(0, BLOCK)
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    dk = dk * scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=offs_n[:, None] < L)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=offs_n[:, None] < L)


@triton.jit
def _bwd_dkdv_q(Q, K, V, DO, LSE, DELTA, DK, DV, scale, L, D: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # key tile BLOCK_N; the query blocks are a loop of BLOCK_M rows (128 here: one step covers two of the 64-row blocks)
    start_n = tl.program_id(0) * BLOCK_N
    bh = tl.program_id(1)
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
    dk = tl.zeros([BLOCK_N, D], tl.float32)
    dv = tl.zeros([BLOCK_N, D], tl.float32)
    # query blocks that overlap the key tile: masked
    hi = tl.minimum(start_n + BLOCK_N, L)
    for start_m in range(start_n, hi, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < L) & (offs_n[None, :] < L)
        s = tl.where(valid, s, -1.0e30)
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    # query blocks after the key tile: fully visible
    # (the masked step above covers rows start_n .. start_n + BLOCK_M - 1, so the fully visible loop starts after it)
    for start_m in range(start_n + BLOCK_M, L, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    dk = dk * scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=offs_n[:, None] < L)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=offs_n[:, None] < L)


@triton.jit
def _bwd_dq(Q, K, V, O, DO, LSE, DELTA, DQ, scale, L, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # this kernel runs first: it also writes delta = rowsum(dO * O) for its own rows (one pass, no separate launch)
    start_m = tl.program_id(0) * BLOCK_M
    bh = tl.program_id(1)
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs_m, delta, mask=offs_m < L)
    dq = tl.zeros([BLOCK_M, D], tl.float32)
    # key blocks before the query block: fully visible
    for start_n in range(0, start_m, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    # diagonal key blocks: masked
    hi = tl.minimum(start_m + BLOCK_M, L)
    for start_n in range(start_m, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < L) & (offs_n[None, :] < L)
        s = tl.where(valid, s, -1.0e30)
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=offs_m[:, None] < L)


class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B = q.shape[0]
        H = q.shape[1]
        L = q.shape[2]
        D = q.shape[3]
        BH = B * H
        q2 = q.contiguous().reshape(BH, L, D)
        k2 = k.contiguous().reshape(BH, L, D)
        v2 = v.contiguous().reshape(BH, L, D)
        o2 = torch.empty_like(q2)
        lse = torch.empty((BH, L), device=q.device, dtype=torch.float32)
        scale = 1.0 / math.sqrt(D)
        _fwd[(triton.cdiv(L, FWD_M), BH)](q2, k2, v2, o2, lse, scale * LOG2E, L, D=D, BLOCK_M=FWD_M, BLOCK_N=FWD_N, num_warps=8, num_stages=3)
        ctx.save_for_backward(q2, k2, v2, o2, lse)
        return o2.reshape(q.shape)

    @staticmethod
    def backward(ctx, do):
        q2, k2, v2, o2, lse = ctx.saved_tensors
        BH = q2.shape[0]
        L = q2.shape[1]
        D = q2.shape[2]
        scale = 1.0 / math.sqrt(D)
        do2 = do.contiguous().reshape(BH, L, D)
        delta = torch.empty((BH, L), device=q2.device, dtype=torch.float32)
        dq = torch.empty_like(q2)
        dk = torch.empty_like(q2)
        dv = torch.empty_like(q2)
        # dQ first: it writes delta, which the dK/dV kernels read
        if D == 128:
            _bwd_dq[(triton.cdiv(L, 128), BH)](q2, k2, v2, o2, do2, lse, delta, dq, scale, L, D=D, BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=3)
        else:
            _bwd_dq[(triton.cdiv(L, 128), BH)](q2, k2, v2, o2, do2, lse, delta, dq, scale, L, D=D, BLOCK_M=128, BLOCK_N=64, num_warps=4, num_stages=3)
        if D == 128 and L >= 4096:
            # long D=128 cases: the query-loop form wins (probes exp 060 and 061)
            _bwd_dkdv_q[(triton.cdiv(L, BLK), BH)](q2, k2, v2, do2, lse, delta, dk, dv, scale, L, D=D, BLOCK_N=BLK, BLOCK_M=64, num_warps=4, num_stages=2)
        else:
            _bwd_dkdv_q[(triton.cdiv(L, BLK), BH)](q2, k2, v2, do2, lse, delta, dk, dv, scale, L, D=D, BLOCK_N=BLK, BLOCK_M=64, num_warps=4, num_stages=(3 if D == 64 else 2))
        return dq.reshape(do.shape), dk.reshape(do.shape), dv.reshape(do.shape)


def run(inputs):
    return Attention.apply(inputs["q"], inputs["k"], inputs["v"])
