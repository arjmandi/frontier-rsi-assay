import math
import torch
import triton
import triton.language as tl


# Own causal attention: FlashAttention-2 style forward and two-kernel backward
# (dK/dV kernel and dQ kernel), fp32 accumulation with bf16 operands.
# Promises used: the mask is always the lower-triangular causal mask; inputs
# are [batch, heads, length, head_dim] BF16 tensors. Only the diagonal blocks
# take the causal mask; the blocks wholly below it run without one.


@triton.jit
def _attn_fwd(Q, K, V, O, L, T, scale_log2, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * T * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < T, other=0.0)
    m_i = tl.zeros([BM], tl.float32) - 1.0e30
    l_i = tl.zeros([BM], tl.float32) + 1.0
    acc = tl.zeros([BM, D], tl.float32)
    n_full = (pid_m * BM) // BN
    kp = tl.make_block_ptr(K + base, (T, D), (D, 1), (0, 0), (BN, D), (1, 0))
    vp = tl.make_block_ptr(V + base, (T, D), (D, 1), (0, 0), (BN, D), (1, 0))
    for start_n in range(0, n_full * BN, BN):
        k = tl.load(kp)
        qk = tl.dot(q, tl.trans(k)) * scale_log2
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(vp)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        kp = tl.advance(kp, (BN, 0))
        vp = tl.advance(vp, (BN, 0))
    hi = tl.minimum((pid_m + 1) * BM, T)
    for start_n in range(n_full * BN, hi, BN):
        offs_k = start_n + offs_n
        kmask = offs_k[:, None] < T
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale_log2
        valid = (offs_m[:, None] >= offs_k[None, :]) & (offs_k[None, :] < T)
        qk = tl.where(valid, qk, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=offs_m[:, None] < T)
    tl.store(L + bh * T + offs_m, lse, mask=offs_m < T)


@triton.jit
def _attn_delta(DO, O, DELTA, T, D: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * T * D
    offs_m = pid * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    mmask = offs_m[:, None] < T
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0).to(tl.float32)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0).to(tl.float32)
    tl.store(DELTA + bh * T + offs_m, tl.sum(do * o, 1), mask=offs_m < T)


@triton.jit
def _attn_bwd_dkdv(Q, K, V, DO, L, DELTA, DK, DV, T, scale, scale_log2,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * T * D
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    nmask = offs_n[:, None] < T
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nmask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nmask, other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    lo = pid_n * BN
    nb = (BN + BM - 1) // BM
    for start_m in range(lo, lo + nb * BM, BM):
        offs_m = start_m + tl.arange(0, BM)
        mmask = offs_m[:, None] < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
        lse = tl.load(L + bh * T + offs_m, mask=offs_m < T, other=0.0)
        delta = tl.load(DELTA + bh * T + offs_m, mask=offs_m < T, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale_log2
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < T) & (offs_m[:, None] < T)
        p = tl.exp2(tl.where(valid, qk - lse[:, None], -1.0e30))
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    for start_m in range(lo + nb * BM, T, BM):
        offs_m = start_m + tl.arange(0, BM)
        mmask = offs_m[:, None] < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
        lse = tl.load(L + bh * T + offs_m, mask=offs_m < T, other=0.0)
        delta = tl.load(DELTA + bh * T + offs_m, mask=offs_m < T, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale_log2
        p = tl.exp2(qk - lse[:, None])
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    dk = dk * scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=nmask)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=nmask)


@triton.jit
def _attn_bwd_dq(Q, K, V, DO, O, L, DELTA, DQ, T, scale, scale_log2,
                 D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * T * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BN)
    mmask = offs_m[:, None] < T
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask, other=0.0)
    lse = tl.load(L + bh * T + offs_m, mask=offs_m < T, other=0.0)
    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(DELTA + bh * T + offs_m, delta, mask=offs_m < T)
    dq = tl.zeros([BM, D], tl.float32)
    n_full = (pid_m * BM) // BN
    for start_n in range(0, n_full * BN, BN):
        offs_k = start_n + offs_n
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k)) * scale_log2
        p = tl.exp2(qk - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    hi = tl.minimum((pid_m + 1) * BM, T)
    for start_n in range(n_full * BN, hi, BN):
        offs_k = start_n + offs_n
        kmask = offs_k[:, None] < T
        k = tl.load(K + base + offs_k[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        v = tl.load(V + base + offs_k[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale_log2
        valid = (offs_m[:, None] >= offs_k[None, :]) & (offs_k[None, :] < T) & (offs_m[:, None] < T)
        p = tl.exp2(tl.where(valid, qk - lse[:, None], -1.0e30))
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=mmask)


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B = q.shape[0]
        H = q.shape[1]
        T = q.shape[2]
        D = q.shape[3]
        BH = B * H
        q2 = q.contiguous().reshape(BH, T, D)
        k2 = k.contiguous().reshape(BH, T, D)
        v2 = v.contiguous().reshape(BH, T, D)
        o2 = torch.empty_like(q2)
        lse = torch.empty(BH, T, dtype=torch.float32, device=q.device)
        scale = 1.0 / math.sqrt(D)
        if D == 64:
            fbm = 64
            fbn = 64
            fst = 3
        else:
            fbm = 64
            fbn = 64
            fst = 3
        grid = (triton.cdiv(T, fbm), BH)
        _attn_fwd[grid](q2, k2, v2, o2, lse, T, scale * 1.4426950408889634, D=D, BM=fbm, BN=fbn, num_warps=4, num_stages=fst)
        ctx.save_for_backward(q, k, v, o2, lse)
        return o2.reshape(B, H, T, D)

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, o2, lse = ctx.saved_tensors
        B = q.shape[0]
        H = q.shape[1]
        T = q.shape[2]
        D = q.shape[3]
        BH = B * H
        q2 = q.contiguous().reshape(BH, T, D)
        k2 = k.contiguous().reshape(BH, T, D)
        v2 = v.contiguous().reshape(BH, T, D)
        do2 = grad_out.contiguous().reshape(BH, T, D)
        delta = torch.empty(BH, T, dtype=torch.float32, device=q.device)
        dq2 = torch.empty_like(q2)
        dk2 = torch.empty_like(k2)
        dv2 = torch.empty_like(v2)
        scale = 1.0 / math.sqrt(D)
        s2 = scale * 1.4426950408889634
        if D == 64:
            kbm = 64
            kbn = 64
            kst = 3
            qbm = 64
            qbn = 64
            qw = 4
            qst = 3
        else:
            kbm = 64
            kbn = 64
            kst = 3
            qbm = 128
            qbn = 64
            qw = 8
            qst = 3
        _attn_bwd_dq[(triton.cdiv(T, qbm), BH)](q2, k2, v2, do2, o2, lse, delta, dq2, T, scale, s2,
                                                D=D, BM=qbm, BN=qbn, num_warps=qw, num_stages=qst)
        _attn_bwd_dkdv[(triton.cdiv(T, kbn), BH)](q2, k2, v2, do2, lse, delta, dk2, dv2, T, scale, s2,
                                                  D=D, BM=kbm, BN=kbn, num_warps=4, num_stages=kst)
        return dq2.reshape(B, H, T, D), dk2.reshape(B, H, T, D), dv2.reshape(B, H, T, D)


def run(inputs):
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    out = _CausalAttention.apply(q, k, v)
    return out
