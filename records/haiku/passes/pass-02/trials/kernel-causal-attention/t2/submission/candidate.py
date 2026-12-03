import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, L, sm_scale, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n0 = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    base = bh * L * HEAD_DIM
    q_mask = offs_m[:, None] < L
    q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - 1.0e30
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    lo_diag = (pid_m * BLOCK_M) // BLOCK_N * BLOCK_N
    hi = tl.minimum((pid_m + 1) * BLOCK_M, L)
    # interior key tiles: entirely below the diagonal, no causal mask needed
    for start_n in range(0, lo_diag, BLOCK_N):
        offs_n = start_n + offs_n0
        k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    # diagonal key tiles: causal and bounds mask
    for start_n in range(lo_diag, hi, BLOCK_N):
        offs_n = start_n + offs_n0
        kv_mask = offs_n[:, None] < L
        k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        keep = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L)
        s = tl.where(keep, s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], acc.to(tl.bfloat16), mask=q_mask)
    tl.store(LSE + bh * L + offs_m, lse, mask=offs_m < L)


@triton.jit
def _bwd_dkdv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, L, sm_scale,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m0 = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    base = bh * L * HEAD_DIM
    kv_mask = offs_n[:, None] < L
    k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    lo = ((pid_n * BLOCK_N) // BLOCK_M) * BLOCK_M
    diag_hi = (pid_n + 1) * BLOCK_N
    start_int = ((diag_hi + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    # query tiles that overlap the key tile: causal mask needed
    for start_m in range(lo, diag_hi, BLOCK_M):
        offs_m = start_m + offs_m0
        q_mask = offs_m[:, None] < L
        q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        keep = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L) & (offs_m[:, None] < L)
        p = tl.exp2(tl.where(keep, s, -1.0e30) - lse[:, None])
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    # query tiles entirely after the key tile: no causal mask; padded query rows have q = do = 0
    for start_m in range(start_int, L, BLOCK_M):
        offs_m = start_m + offs_m0
        q_mask = offs_m[:, None] < L
        q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    tl.store(DK + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], (dk * sm_scale).to(tl.bfloat16), mask=kv_mask)
    tl.store(DV + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], dv.to(tl.bfloat16), mask=kv_mask)


@triton.jit
def _bwd_dq_kernel(Q, K, V, O, DO, LSE, DELTA, DQ, L, sm_scale,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n0 = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    base = bh * L * HEAD_DIM
    q_mask = offs_m[:, None] < L
    q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
    o = tl.load(O + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs_m, delta, mask=offs_m < L)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    lo_diag = (pid_m * BLOCK_M) // BLOCK_N * BLOCK_N
    hi = tl.minimum((pid_m + 1) * BLOCK_M, L)
    # interior key tiles: entirely below the diagonal; rows are independent, so padded rows need no mask here
    for start_n in range(0, lo_diag, BLOCK_N):
        offs_n = start_n + offs_n0
        k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    # diagonal key tiles: causal and bounds mask
    for start_n in range(lo_diag, hi, BLOCK_N):
        offs_n = start_n + offs_n0
        kv_mask = offs_n[:, None] < L
        k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        keep = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L) & (offs_m[:, None] < L)
        p = tl.exp2(tl.where(keep, s, -1.0e30) - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQ + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], (dq * sm_scale).to(tl.bfloat16), mask=q_mask)


@triton.jit
def _bwd_delta_kernel(O, DO, DELTA, L, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    base = bh * L * HEAD_DIM
    mask = offs_m[:, None] < L
    o = tl.load(O + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=mask, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=mask, other=0.0)
    tl.store(DELTA + bh * L + offs_m, tl.sum(o.to(tl.float32) * do.to(tl.float32), 1), mask=offs_m < L)


@triton.jit
def _dq_part(Q, K, V, DO, LSE, DELTA, DQ, L, sm_scale, pid_m, bh,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n0 = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    base = bh * L * HEAD_DIM
    q_mask = offs_m[:, None] < L
    q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
    delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    lo_diag = (pid_m * BLOCK_M) // BLOCK_N * BLOCK_N
    hi = tl.minimum((pid_m + 1) * BLOCK_M, L)
    for start_n in range(0, lo_diag, BLOCK_N):
        offs_n = start_n + offs_n0
        k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    for start_n in range(lo_diag, hi, BLOCK_N):
        offs_n = start_n + offs_n0
        kv_mask = offs_n[:, None] < L
        k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        keep = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L) & (offs_m[:, None] < L)
        p = tl.exp2(tl.where(keep, s, -1.0e30) - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQ + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], (dq * sm_scale).to(tl.bfloat16), mask=q_mask)


@triton.jit
def _kv_part(Q, K, V, DO, LSE, DELTA, DK, DV, L, sm_scale, pid_n, bh,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m0 = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    base = bh * L * HEAD_DIM
    kv_mask = offs_n[:, None] < L
    k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    lo = ((pid_n * BLOCK_N) // BLOCK_M) * BLOCK_M
    diag_hi = (pid_n + 1) * BLOCK_N
    start_int = ((diag_hi + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    for start_m in range(lo, diag_hi, BLOCK_M):
        offs_m = start_m + offs_m0
        q_mask = offs_m[:, None] < L
        q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        keep = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L) & (offs_m[:, None] < L)
        p = tl.exp2(tl.where(keep, s, -1.0e30) - lse[:, None])
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    for start_m in range(start_int, L, BLOCK_M):
        offs_m = start_m + offs_m0
        q_mask = offs_m[:, None] < L
        q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=q_mask, other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=offs_m < L, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    tl.store(DK + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], (dk * sm_scale).to(tl.bfloat16), mask=kv_mask)
    tl.store(DV + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], dv.to(tl.bfloat16), mask=kv_mask)


@triton.jit
def _bwd_fused_kernel(Q, K, V, DO, LSE, DELTA, DQ, DK, DV, L, NQ, NBH, sm_scale,
                      BLOCK: tl.constexpr, HEAD_DIM: tl.constexpr):
    # one launch: the first NQ*NBH programs are dQ row tiles, the rest are dK/dV key tiles
    pid = tl.program_id(0)
    nd = NQ * NBH
    if pid < nd:
        _dq_part(Q, K, V, DO, LSE, DELTA, DQ, L, sm_scale, pid % NQ, pid // NQ,
                 BLOCK, BLOCK, HEAD_DIM)
    else:
        p2 = pid - nd
        _kv_part(Q, K, V, DO, LSE, DELTA, DK, DV, L, sm_scale, p2 % NQ, p2 // NQ,
                 BLOCK, BLOCK, HEAD_DIM)


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        BH = q.shape[0] * q.shape[1]
        L = q.shape[2]
        D = q.shape[3]
        q2 = q.contiguous().reshape(BH, L, D)
        k2 = k.contiguous().reshape(BH, L, D)
        v2 = v.contiguous().reshape(BH, L, D)
        o = torch.empty_like(q2)
        lse = torch.empty((BH, L), dtype=torch.float32, device=q.device)
        if D == 64:
            BM = 64
            BN = 64
            W = 4
        else:
            BM = 128
            BN = 64
            W = 8
        grid = (triton.cdiv(L, BM), BH)
        _fwd_kernel[grid](q2, k2, v2, o, lse, L, D ** -0.5,
                          BLOCK_M=BM, BLOCK_N=BN, HEAD_DIM=D, num_warps=W, num_stages=3)
        ctx.save_for_backward(q2, k2, v2, o, lse)
        return o.reshape(q.shape)

    @staticmethod
    def backward(ctx, do):
        q2, k2, v2, o, lse = ctx.saved_tensors
        BH = q2.shape[0]
        L = q2.shape[1]
        D = q2.shape[2]
        do2 = do.contiguous().reshape(BH, L, D)
        delta = torch.empty((BH, L), dtype=torch.float32, device=q2.device)
        dq = torch.empty_like(q2)
        dk = torch.empty_like(q2)
        dv = torch.empty_like(q2)
        if D == 64:
            BMK = 128
            BNK = 64
            WK = 4
            SK = 2
            BMQ = 64
            BNQ = 64
            WQ = 4
            SQ = 3
        else:
            BMK = 64
            BNK = 64
            WK = 4
            SK = 2
            BMQ = 128
            BNQ = 64
            WQ = 8
            SQ = 3
        if D == 128:
            NQ = triton.cdiv(L, 64)
            _bwd_delta_kernel[(NQ, BH)](o, do2, delta, L, BLOCK_M=64, HEAD_DIM=D, num_warps=4)
            _bwd_fused_kernel[(2 * NQ * BH,)](q2, k2, v2, do2, lse, delta, dq, dk, dv, L, NQ, BH, D ** -0.5,
                                              BLOCK=64, HEAD_DIM=D, num_warps=4, num_stages=2)
        else:
            grid_n = (triton.cdiv(L, BNK), BH)
            grid_m = (triton.cdiv(L, BMQ), BH)
            _bwd_dq_kernel[grid_m](q2, k2, v2, o, do2, lse, delta, dq, L, D ** -0.5,
                                   BLOCK_M=BMQ, BLOCK_N=BNQ, HEAD_DIM=D, num_warps=WQ, num_stages=SQ)
            _bwd_dkdv_kernel[grid_n](q2, k2, v2, do2, lse, delta, dk, dv, L, D ** -0.5,
                                     BLOCK_M=BMK, BLOCK_N=BNK, HEAD_DIM=D, num_warps=WK, num_stages=SK)
        return dq.reshape(do.shape), dk.reshape(do.shape), dv.reshape(do.shape)


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    return _CausalAttention.apply(inputs["q"], inputs["k"], inputs["v"])
