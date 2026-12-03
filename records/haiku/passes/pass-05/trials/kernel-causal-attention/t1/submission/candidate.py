import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634

# Block sizes and launch settings per head dimension: fwd = (BM, BN, warps, stages);
# dkdv = (BM, BN, warps, stages) with BN the key block; dq = (BM, BN, warps, stages) with BM the query block.
CFG = {
    64: {"fwd": (64, 64, 4, 3), "dkdv": (64, 64, 4, 2), "dq": (64, 64, 4, 2)},
    128: {"fwd": (64, 64, 4, 3), "dkdv": (64, 64, 4, 2), "dq": (64, 64, 4, 2)},
}


@triton.jit
def _attn_fwd(Q, K, V, O, LSE, L, N, sm2, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    nm = (L + BM - 1) // BM
    pid_bh, pid_j = tl.swizzle2d(tl.program_id(0) // nm, tl.program_id(0) % nm, N, nm, 8)
    pid_m = nm - 1 - pid_j
    base = pid_bh * L * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    qm = offs_m[:, None] < L
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=qm, other=0.0)
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    m_start = pid_m * BM
    kp = tl.make_block_ptr(K + base, (L, D), (D, 1), (0, 0), (BN, D), (1, 0))
    vp = tl.make_block_ptr(V + base, (L, D), (D, 1), (0, 0), (BN, D), (1, 0))
    # keys strictly before this query block: every one is visible to every row, no mask
    for start_n in range(0, m_start, BN):
        k = tl.load(kp)
        s = tl.dot(q, tl.trans(k)) * sm2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(vp)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        kp = tl.advance(kp, (BN, 0))
        vp = tl.advance(vp, (BN, 0))
    # diagonal keys of this block: causal and length mask
    hi = tl.minimum(m_start + BM, L)
    for start_n in range(m_start, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        kv_mask = offs_n[:, None] < L
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * sm2
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L)
        s = tl.where(valid, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=qm)
    tl.store(LSE + pid_bh * L + offs_m, lse, mask=offs_m < L)


@triton.jit
def _attn_delta(O, DO, DELTA, L, BM: tl.constexpr, D: tl.constexpr):
    pid_m = (L + BM - 1) // BM - 1 - tl.program_id(0)
    pid_bh = tl.program_id(1)
    base = pid_bh * L * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    msk = offs_m[:, None] < L
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=msk, other=0.0).to(tl.float32)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=msk, other=0.0).to(tl.float32)
    tl.store(DELTA + pid_bh * L + offs_m, tl.sum(o * do, 1), mask=offs_m < L)


@triton.jit
def _dkdv_body(Q, K, V, DO, LSE, DELTA, DK, DV, pid_n, pid_bh, L, sm, sm2,
               BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    base = pid_bh * L * D
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    kv_mask = offs_n[:, None] < L
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    lo = (pid_n * BN) // BM * BM
    dend = pid_n * BN + BN
    # query blocks that reach this key block's diagonal: causal and length mask
    for start_m in range(lo, dend, BM):
        offs_m = start_m + tl.arange(0, BM)
        qm = offs_m[:, None] < L
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=qm, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=qm, other=0.0)
        lse = tl.load(LSE + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * sm2
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < L) & (offs_n[None, :] < L)
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    # query blocks strictly after this key block: every query sees every key, no causal mask
    start_b = lo + ((dend - lo + BM - 1) // BM) * BM
    for start_m in range(start_b, L, BM):
        offs_m = start_m + tl.arange(0, BM)
        qm = offs_m[:, None] < L
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=qm, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=qm, other=0.0)
        lse = tl.load(LSE + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
        p = tl.exp2(tl.dot(q, tl.trans(k)) * sm2 - lse[:, None])
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    dk = dk * sm
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=kv_mask)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=kv_mask)


@triton.jit
def _dq_body(Q, K, V, DO, LSE, DELTA, DQ, pid_m, pid_bh, L, sm, sm2,
             BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    base = pid_bh * L * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    qm = offs_m[:, None] < L
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=qm, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=qm, other=0.0)
    lse = tl.load(LSE + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
    delta = tl.load(DELTA + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
    dq = tl.zeros([BM, D], tl.float32)
    m_start = pid_m * BM
    # keys strictly before this query block: all visible, no causal mask
    kp = tl.make_block_ptr(K + base, (L, D), (D, 1), (0, 0), (BN, D), (1, 0))
    vp = tl.make_block_ptr(V + base, (L, D), (D, 1), (0, 0), (BN, D), (1, 0))
    for start_n in range(0, m_start, BN):
        k = tl.load(kp)
        v = tl.load(vp)
        p = tl.exp2(tl.dot(q, tl.trans(k)) * sm2 - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
        kp = tl.advance(kp, (BN, 0))
        vp = tl.advance(vp, (BN, 0))
    # diagonal keys of this block: causal and length mask
    hi = tl.minimum(m_start + BM, L)
    for start_n in range(m_start, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        kv_mask = offs_n[:, None] < L
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * sm2
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L) & (offs_m[:, None] < L)
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=qm)


@triton.jit
def _attn_bwd_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV, L, sm, sm2,
                   BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    _dkdv_body(Q, K, V, DO, LSE, DELTA, DK, DV, tl.program_id(0), tl.program_id(1), L, sm, sm2, BM, BN, D)


@triton.jit
def _attn_bwd_dq(Q, K, V, DO, LSE, DELTA, DQ, L, N, sm, sm2,
                 BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    nm = (L + BM - 1) // BM
    pid_bh, pid_j = tl.swizzle2d(tl.program_id(0) // nm, tl.program_id(0) % nm, N, nm, 8)
    _dq_body(Q, K, V, DO, LSE, DELTA, DQ, nm - 1 - pid_j, pid_bh, L, sm, sm2, BM, BN, D)


@triton.jit
def _attn_bwd_fused(Q, K, V, DO, LSE, DELTA, DK, DV, DQ, L, N, sm, sm2,
                    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    # one launch: the key-block programs first (longest first), then the dQ programs
    pid = tl.program_id(0)
    nk = (L + BN - 1) // BN
    nm = (L + BM - 1) // BM
    if pid < nk * N:
        pid_bh = pid // nk
        pid_n = nk - 1 - pid % nk
        _dkdv_body(Q, K, V, DO, LSE, DELTA, DK, DV, pid_n, pid_bh, L, sm, sm2, BM, BN, D)
    else:
        r = pid - nk * N
        pid_bh, pid_j = tl.swizzle2d(r // nm, r % nm, N, nm, 8)
        _dq_body(Q, K, V, DO, LSE, DELTA, DQ, nm - 1 - pid_j, pid_bh, L, sm, sm2, BM, BN, D)


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B = q.shape[0]
        H = q.shape[1]
        L = q.shape[2]
        D = q.shape[3]
        N = B * H
        sm = (1.0 / D) ** 0.5
        qf = q.reshape(N, L, D)
        kf = k.reshape(N, L, D)
        vf = v.reshape(N, L, D)
        o = torch.empty_like(qf)
        lse = torch.empty((N, L), device=q.device, dtype=torch.float32)
        BM, BN, nw, ns = CFG[D]["fwd"]
        _attn_fwd[(((L + BM - 1) // BM) * N,)](qf, kf, vf, o, lse, L, N, sm * LOG2E, BM=BM, BN=BN, D=D,
                                            num_warps=nw, num_stages=ns)
        ctx.save_for_backward(q, k, v, o, lse)
        return o.reshape(B, H, L, D)

    @staticmethod
    def backward(ctx, grad):
        q, k, v, o, lse = ctx.saved_tensors
        N = o.shape[0]
        L = o.shape[1]
        D = o.shape[2]
        sm = (1.0 / D) ** 0.5
        do = grad.contiguous().reshape(N, L, D)
        qf = q.reshape(N, L, D)
        kf = k.reshape(N, L, D)
        vf = v.reshape(N, L, D)
        delta = torch.empty((N, L), device=do.device, dtype=torch.float32)
        _attn_delta[((L + 63) // 64, N)](o, do, delta, L, BM=64, D=D, num_warps=4)
        dq = torch.empty_like(qf)
        dk = torch.empty_like(qf)
        dv = torch.empty_like(qf)
        if D >= 64:
            BM, BN, nw, ns = CFG[D]["dkdv"]
            _attn_bwd_fused[(((L + BN - 1) // BN) * N + ((L + BM - 1) // BM) * N,)](
                qf, kf, vf, do, lse, delta, dk, dv, dq, L, N, sm, sm * LOG2E,
                BM=BM, BN=BN, D=D, num_warps=nw, num_stages=ns)
        else:
            BM, BN, nw, ns = CFG[D]["dkdv"]
            _attn_bwd_dkdv[((L + BN - 1) // BN, N)](qf, kf, vf, do, lse, delta, dk, dv, L, sm, sm * LOG2E,
                                                     BM=BM, BN=BN, D=D, num_warps=nw, num_stages=ns)
            BM, BN, nw, ns = CFG[D]["dq"]
            _attn_bwd_dq[(((L + BM - 1) // BM) * N,)](qf, kf, vf, do, lse, delta, dq, L, N, sm, sm * LOG2E,
                                                       BM=BM, BN=BN, D=D, num_warps=nw, num_stages=ns)
        return dq.reshape(q.shape), dk.reshape(q.shape), dv.reshape(q.shape)


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    q = inputs["q"].contiguous()
    k = inputs["k"].contiguous()
    v = inputs["v"].contiguous()
    return _CausalAttention.apply(q, k, v)
