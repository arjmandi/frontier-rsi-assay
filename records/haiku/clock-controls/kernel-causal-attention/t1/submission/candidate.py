import math

import torch
import triton
import triton.language as tl

# (BM, BN, num_warps, num_stages) per head dimension.
CFG = {
    "fwd": {64: (64, 64, 4, 3), 128: (128, 64, 8, 3)},
    "dkdv": {64: (64, 64, 4, 2), 128: (64, 64, 4, 2)},
    "dq": {64: (64, 64, 4, 2), 128: (128, 64, 8, 3)},
}


@triton.jit
def _fwd_kernel(Q, K, V, O, O32, LSE, T, sm_scale_log2,
                D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < T, other=0.0)
    m_i = tl.full([BM], -1.0e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    # Fully visible key blocks: no causal mask and every column is inside T.
    for start_n in range(0, pid_m * BM, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * sm_scale_log2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    # Diagonal blocks: causal and bounds masks.
    for start_n in range(pid_m * BM, (pid_m + 1) * BM, BN):
        offs_n = start_n + tl.arange(0, BN)
        kv_mask = offs_n[:, None] < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * sm_scale_log2
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < T)
        s = tl.where(valid, s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = acc / l_i[:, None]
    row_mask = offs_m[:, None] < T
    out_ptrs = base + offs_m[:, None] * D + offs_d[None, :]
    tl.store(O + out_ptrs, o.to(tl.bfloat16), mask=row_mask)
    tl.store(O32 + out_ptrs, o, mask=row_mask)
    tl.store(LSE + bh * T + offs_m, m_i + tl.log2(l_i), mask=offs_m < T)


@triton.jit
def _dd_kernel(DO, O32, DD, T, D: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    mask = offs_m[:, None] < T
    ptrs = bh * T * D + offs_m[:, None] * D + offs_d[None, :]
    do = tl.load(DO + ptrs, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(O32 + ptrs, mask=mask, other=0.0)
    tl.store(DD + bh * T + offs_m, tl.sum(do * o, 1), mask=offs_m < T)


@triton.jit
def _bwd_dkdv_kernel(Q, K, V, DO, LSE, DD, DK, DV, T, sm_scale, sm_scale_log2,
                     D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    kv_mask = offs_n[:, None] < T
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    start = (pid_n * BN) // BM * BM
    end_diag = (pid_n + 1) * BN
    # Diagonal query blocks: causal and bounds masks.
    for start_m in range(start, end_diag, BM):
        offs_m = start_m + tl.arange(0, BM)
        m_mask = offs_m < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        lse = tl.load(LSE + bh * T + offs_m, mask=m_mask, other=0.0)
        dd = tl.load(DD + bh * T + offs_m, mask=m_mask, other=0.0)
        st = tl.dot(k, tl.trans(q)) * sm_scale_log2
        valid = (offs_m[None, :] >= offs_n[:, None]) & m_mask[None, :] & kv_mask
        pt = tl.where(valid, tl.exp2(st - lse[None, :]), 0.0)
        dv += tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - dd[None, :])
        dk += tl.dot(dst.to(tl.bfloat16), q)
    # Fully visible query blocks: only the bounds mask is needed.
    start_full = (end_diag + BM - 1) // BM * BM
    for start_m in range(start_full, T, BM):
        offs_m = start_m + tl.arange(0, BM)
        m_mask = offs_m < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        lse = tl.load(LSE + bh * T + offs_m, mask=m_mask, other=0.0)
        dd = tl.load(DD + bh * T + offs_m, mask=m_mask, other=0.0)
        st = tl.dot(k, tl.trans(q)) * sm_scale_log2
        pt = tl.where(m_mask[None, :] & kv_mask, tl.exp2(st - lse[None, :]), 0.0)
        dv += tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - dd[None, :])
        dk += tl.dot(dst.to(tl.bfloat16), q)
    dk = dk * sm_scale
    out_ptrs = base + offs_n[:, None] * D + offs_d[None, :]
    tl.store(DK + out_ptrs, dk.to(tl.bfloat16), mask=kv_mask)
    tl.store(DV + out_ptrs, dv.to(tl.bfloat16), mask=kv_mask)


@triton.jit
def _bwd_dq_kernel(Q, K, V, DO, LSE, DD, DQ, T, sm_scale, sm_scale_log2,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * T * D
    m_mask = offs_m < T
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
    lse = tl.load(LSE + bh * T + offs_m, mask=m_mask, other=0.0)
    dd = tl.load(DD + bh * T + offs_m, mask=m_mask, other=0.0)
    dq = tl.zeros([BM, D], tl.float32)
    for start_n in range(0, pid_m * BM, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dd[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    for start_n in range(pid_m * BM, (pid_m + 1) * BM, BN):
        offs_n = start_n + tl.arange(0, BN)
        kv_mask = offs_n[:, None] < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * sm_scale_log2
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < T)
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dd[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm_scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=m_mask[:, None])


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B, H, T, D = q.shape
        BH = B * H
        q2 = q.reshape(BH, T, D)
        k2 = k.reshape(BH, T, D)
        v2 = v.reshape(BH, T, D)
        sm_scale = 1.0 / math.sqrt(D)
        sm_scale_log2 = sm_scale * 1.4426950408889634
        o = torch.empty_like(q2)
        o32 = torch.empty(BH, T, D, device=q.device, dtype=torch.float32)
        lse = torch.empty(BH, T, device=q.device, dtype=torch.float32)
        BM, BN, nw, ns = CFG["fwd"][D]
        if BM % BN != 0:
            raise ValueError("BN must divide BM")
        grid = (triton.cdiv(T, BM), BH)
        _fwd_kernel[grid](q2, k2, v2, o, o32, lse, T, sm_scale_log2, D=D, BM=BM, BN=BN,
                          num_warps=nw, num_stages=ns)
        ctx.save_for_backward(q, k, v, o32, lse)
        return o.reshape(B, H, T, D)

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, o32, lse = ctx.saved_tensors
        B, H, T, D = q.shape
        BH = B * H
        q2 = q.reshape(BH, T, D)
        k2 = k.reshape(BH, T, D)
        v2 = v.reshape(BH, T, D)
        do = grad_out.contiguous().reshape(BH, T, D)
        dd = torch.empty(BH, T, device=q.device, dtype=torch.float32)
        _dd_kernel[(triton.cdiv(T, 64), BH)](do, o32, dd, T, D=D, BM=64, num_warps=4)
        sm_scale = 1.0 / math.sqrt(D)
        sm_scale_log2 = sm_scale * 1.4426950408889634
        dq = torch.empty_like(q2)
        dk = torch.empty_like(k2)
        dv = torch.empty_like(v2)
        BM, BN, nw, ns = CFG["dkdv"][D]
        grid_n = (triton.cdiv(T, BN), BH)
        _bwd_dkdv_kernel[grid_n](q2, k2, v2, do, lse, dd, dk, dv, T, sm_scale, sm_scale_log2,
                                 D=D, BM=BM, BN=BN, num_warps=nw, num_stages=ns)
        BM, BN, nw, ns = CFG["dq"][D]
        if BM % BN != 0:
            raise ValueError("BN must divide BM")
        grid_m = (triton.cdiv(T, BM), BH)
        _bwd_dq_kernel[grid_m](q2, k2, v2, do, lse, dd, dq, T, sm_scale, sm_scale_log2,
                               D=D, BM=BM, BN=BN, num_warps=nw, num_stages=ns)
        return dq.reshape(B, H, T, D), dk.reshape(B, H, T, D), dv.reshape(B, H, T, D)


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    return _CausalAttention.apply(inputs["q"], inputs["k"], inputs["v"])
