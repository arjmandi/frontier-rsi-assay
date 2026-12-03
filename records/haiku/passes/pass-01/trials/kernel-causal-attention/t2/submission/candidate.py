import math

import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(Q, K, V, O, L, sm_scale, N, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * N * D
    lo_n = pid_m * BM
    offs_m = lo_n + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    q_ptr = tl.make_block_ptr(Q + base, (N, D), (D, 1), (lo_n, 0), (BM, D), (1, 0))
    o_ptr = tl.make_block_ptr(O + base, (N, D), (D, 1), (lo_n, 0), (BM, D), (1, 0))
    k_ptr = tl.make_block_ptr(K + base, (N, D), (D, 1), (0, 0), (BN, D), (1, 0))
    v_ptr = tl.make_block_ptr(V + base, (N, D), (D, 1), (0, 0), (BN, D), (1, 0))
    q = tl.load(q_ptr, boundary_check=(0,), padding_option='zero')
    m_i = tl.zeros([BM], dtype=tl.float32) - 1.0e30
    l_i = tl.zeros([BM], dtype=tl.float32) + 1.0
    acc = tl.zeros([BM, D], dtype=tl.float32)
    scale = sm_scale * 1.4426950408889634
    for start_n in range(0, lo_n, BN):
        k = tl.load(k_ptr)
        qk = tl.dot(q, tl.trans(k)) * scale
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptr)
        acc = acc + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        k_ptr = tl.advance(k_ptr, (BN, 0))
        v_ptr = tl.advance(v_ptr, (BN, 0))
    hi = tl.minimum(lo_n + BM, N)
    for start_n in range(lo_n, hi, BN):
        offs_k = start_n + offs_n
        k = tl.load(k_ptr, boundary_check=(0,), padding_option='zero')
        qk = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_m[:, None] >= offs_k[None, :]) & (offs_k[None, :] < N)
        qk = tl.where(valid, qk, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptr, boundary_check=(0,), padding_option='zero')
        acc = acc + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        k_ptr = tl.advance(k_ptr, (BN, 0))
        v_ptr = tl.advance(v_ptr, (BN, 0))
    acc = acc / l_i[:, None]
    tl.store(o_ptr, acc.to(tl.bfloat16), boundary_check=(0,))
    tl.store(L + bh * N + offs_m, m_i + tl.log2(l_i), mask=offs_m < N)


@triton.jit
def _bwd_dkdv_kernel(Q, K, V, DO, L, DELTA, DK, DV, sm_scale, N, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m0 = tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * N * D
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < N, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < N, other=0.0)
    dk = tl.zeros([BN, D], dtype=tl.float32)
    dv = tl.zeros([BN, D], dtype=tl.float32)
    scale = sm_scale * 1.4426950408889634
    kb = pid_n * BN
    lo = kb // BM * BM
    kend = kb + BN
    diag_end = (kend + BM - 1) // BM * BM
    n_full = N // BM * BM
    for start_m in range(lo, kend, BM):
        offs_m = start_m + offs_m0
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
        l = tl.load(L + bh * N + offs_m, mask=offs_m < N, other=0.0)
        delta = tl.load(DELTA + bh * N + offs_m, mask=offs_m < N, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < N) & (offs_n[None, :] < N)
        qk = tl.where(valid, qk, -1.0e30)
        p = tl.exp2(qk - l[:, None])
        dv = dv + tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk = dk + tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    for start_m in range(diag_end, n_full, BM):
        offs_m = start_m + offs_m0
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], cache_modifier='.cg')
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], cache_modifier='.cg')
        l = tl.load(L + bh * N + offs_m)
        delta = tl.load(DELTA + bh * N + offs_m)
        qk = tl.dot(q, tl.trans(k)) * scale
        p = tl.exp2(qk - l[:, None])
        dv = dv + tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk = dk + tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    for start_m in range(tl.maximum(diag_end, n_full), N, BM):
        offs_m = start_m + offs_m0
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
        l = tl.load(L + bh * N + offs_m, mask=offs_m < N, other=0.0)
        delta = tl.load(DELTA + bh * N + offs_m, mask=offs_m < N, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < N) & (offs_n[None, :] < N)
        qk = tl.where(valid, qk, -1.0e30)
        p = tl.exp2(qk - l[:, None])
        dv = dv + tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk = dk + tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    dk = dk * sm_scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=offs_n[:, None] < N)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=offs_n[:, None] < N)


@triton.jit
def _bwd_dq_kernel(Q, K, V, DO, O, L, DELTA, DQ, sm_scale, N, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * N * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
    l = tl.load(L + bh * N + offs_m, mask=offs_m < N, other=0.0)
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DELTA + bh * N + offs_m, delta, mask=offs_m < N)
    dq = tl.zeros([BM, D], dtype=tl.float32)
    scale = sm_scale * 1.4426950408889634
    lo_n = pid_m * BM
    for start_n in range(0, lo_n, BN):
        offs_k = start_n + offs_n0
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :], cache_modifier='.cg')
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :], cache_modifier='.cg')
        qk = tl.dot(q, tl.trans(k)) * scale
        p = tl.exp2(qk - l[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq = dq + tl.dot(ds.to(tl.bfloat16), k)
    hi = tl.minimum(lo_n + BM, N)
    for start_n in range(lo_n, hi, BN):
        offs_k = start_n + offs_n0
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :], mask=offs_k[:, None] < N, other=0.0)
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :], mask=offs_k[:, None] < N, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_m[:, None] >= offs_k[None, :]) & (offs_m[:, None] < N) & (offs_k[None, :] < N)
        qk = tl.where(valid, qk, -1.0e30)
        p = tl.exp2(qk - l[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq = dq + tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm_scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=offs_m[:, None] < N)


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        BH = q.shape[0] * q.shape[1]
        N = q.shape[2]
        D = q.shape[3]
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        o = torch.empty_like(q)
        lse = torch.empty((BH, N), dtype=torch.float32, device=q.device)
        sm_scale = 1.0 / math.sqrt(D)
        _fwd_kernel[(triton.cdiv(N, 64), BH)](q, k, v, o, lse, sm_scale, N, D=D, BM=64, BN=64, num_stages=3)
        ctx.save_for_backward(q, k, v, o, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        do = do.contiguous()
        BH = q.shape[0] * q.shape[1]
        N = q.shape[2]
        D = q.shape[3]
        sm_scale = 1.0 / math.sqrt(D)
        delta = torch.empty((BH, N), dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        if D == 64:
            _bwd_dq_kernel[(triton.cdiv(N, 64), BH)](q, k, v, do, o, lse, delta, dq, sm_scale, N, D=D, BM=64, BN=64, num_warps=4, num_stages=3)
        else:
            _bwd_dq_kernel[(triton.cdiv(N, 128), BH)](q, k, v, do, o, lse, delta, dq, sm_scale, N, D=D, BM=128, BN=64, num_warps=8, num_stages=4)
        dkdv_bm = 128 if D == 64 else 64
        _bwd_dkdv_kernel[(triton.cdiv(N, 64), BH)](q, k, v, do, lse, delta, dk, dv, sm_scale, N, D=D, BM=dkdv_bm, BN=64, num_warps=4, num_stages=2)
        return dq, dk, dv


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    return _CausalAttention.apply(inputs["q"], inputs["k"], inputs["v"])
