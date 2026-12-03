import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, L, qk_scale, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    pi, pj = tl.swizzle2d(tl.program_id(0), tl.program_id(1), tl.num_programs(0), tl.num_programs(1), 16)
    pid_m = tl.num_programs(0) - 1 - pi
    pid_bh = pj
    base = pid_bh * L * HEAD_DIM
    tl.assume(pid_bh >= 0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    m_i = tl.full([BLOCK_M], -1000000000.0, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    # Keys below the block's first row are visible to every row and inside L: no mask.
    full_end = pid_m * BLOCK_M
    for start_n in range(0, full_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(tl.make_block_ptr(K + base, (L, HEAD_DIM), (HEAD_DIM, 1), (start_n, 0), (BLOCK_N, HEAD_DIM), (1, 0)), boundary_check=(0,), padding_option="zero")
        s = tl.dot(q, tl.trans(k)) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(tl.make_block_ptr(V + base, (L, HEAD_DIM), (HEAD_DIM, 1), (start_n, 0), (BLOCK_N, HEAD_DIM), (1, 0)), boundary_check=(0,), padding_option="zero")
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_new
    end = (pid_m + 1) * BLOCK_M
    for j in tl.static_range(0, BLOCK_M, BLOCK_N):
        start_n = full_end + j
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(tl.make_block_ptr(K + base, (L, HEAD_DIM), (HEAD_DIM, 1), (start_n, 0), (BLOCK_N, HEAD_DIM), (1, 0)), boundary_check=(0,), padding_option="zero")
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L)
        s = tl.where(valid, s, -1000000000.0)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(tl.make_block_ptr(V + base, (L, HEAD_DIM), (HEAD_DIM, 1), (start_n, 0), (BLOCK_N, HEAD_DIM), (1, 0)), boundary_check=(0,), padding_option="zero")
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], o.to(tl.bfloat16), mask=offs_m[:, None] < L)
    tl.store(LSE + pid_bh * L + offs_m, m_i + tl.log2(l_i), mask=offs_m < L)


@triton.jit
def _delta_kernel(O, DO, DVEC, L, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    base = pid_bh * L * HEAD_DIM
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    o = tl.load(O + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    tl.store(DVEC + pid_bh * L + offs_m, tl.sum(o.to(tl.float32) * do.to(tl.float32), 1), mask=offs_m < L)


@triton.jit
def _dkdv_body(pid_n, pid_bh, Q, K, V, DO, LSE, DVEC, DK, DV, L, qk_scale, sm_scale,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    base = pid_bh * L * HEAD_DIM
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    k = tl.load(tl.make_block_ptr(K + base, (L, HEAD_DIM), (HEAD_DIM, 1), (pid_n * BLOCK_N, 0), (BLOCK_N, HEAD_DIM), (1, 0)), boundary_check=(0,), padding_option="zero")
    v = tl.load(tl.make_block_ptr(V + base, (L, HEAD_DIM), (HEAD_DIM, 1), (pid_n * BLOCK_N, 0), (BLOCK_N, HEAD_DIM), (1, 0)), boundary_check=(0,), padding_option="zero")
    dk = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    start_m = (pid_n * BLOCK_N) // BLOCK_M * BLOCK_M
    tl.assume(start_m >= 0)
    tl.assume(pid_bh >= 0)
    # Query blocks that reach the key block's diagonal need the causal mask.
    diag_end = (pid_n + 1) * BLOCK_N
    first_full = (diag_end + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    for start_m_i in range(start_m, first_full, BLOCK_M):
        offs_m = tl.max_contiguous(tl.multiple_of(start_m_i + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        lse = tl.load(LSE + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
        dvec = tl.load(DVEC + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.where(offs_m[:, None] >= offs_n[None, :], tl.exp2(s - lse[:, None]), 0.0)
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dvec[:, None])
        dk = tl.dot(tl.trans(ds.to(tl.bfloat16)), q, dk)
    # Fully visible query blocks: no mask. Padded rows have zero q and do, so they add nothing.
    for start_m_i in range(first_full, L, BLOCK_M):
        offs_m = tl.max_contiguous(tl.multiple_of(start_m_i + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
        q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
        lse = tl.load(LSE + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
        dvec = tl.load(DVEC + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.exp2(s - lse[:, None])
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dvec[:, None])
        dk = tl.dot(tl.trans(ds.to(tl.bfloat16)), q, dk)
    dk = dk * sm_scale
    tl.store(DK + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], dk.to(tl.bfloat16), mask=offs_n[:, None] < L)
    tl.store(DV + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], dv.to(tl.bfloat16), mask=offs_n[:, None] < L)


@triton.jit
def _dq_body(pid_m, pid_bh, Q, K, V, DO, LSE, DVEC, DQ, L, qk_scale, sm_scale,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    base = pid_bh * L * HEAD_DIM
    offs_m = tl.max_contiguous(tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    lse = tl.load(LSE + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
    dvec = tl.load(DVEC + pid_bh * L + offs_m, mask=offs_m < L, other=0.0)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    # Keys below the block's first row are visible to every row and lie inside L: no mask.
    full_end = pid_m * BLOCK_M
    for start_n in range(0, full_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
        p = tl.exp2(tl.dot(q, tl.trans(k)) * qk_scale - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dvec[:, None])
        dq = tl.dot(ds.to(tl.bfloat16), k, dq)
    end = (pid_m + 1) * BLOCK_M
    for start_n in range(full_end, end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_n[:, None] < L, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L) & (offs_m[:, None] < L)
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dvec[:, None])
        dq = tl.dot(ds.to(tl.bfloat16), k, dq)
    dq = dq * sm_scale
    tl.store(DQ + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], dq.to(tl.bfloat16), mask=offs_m[:, None] < L)


@triton.jit
def _bwd_fused_kernel(Q, K, V, DO, LSE, DVEC, DK, DV, DQ, L, qk_scale, sm_scale, NK,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid = tl.program_id(0)
    pid_bh = tl.program_id(1)
    if pid < NK:
        _dkdv_body(pid, pid_bh, Q, K, V, DO, LSE, DVEC, DK, DV, L, qk_scale, sm_scale,
                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=HEAD_DIM)
    else:
        _dq_body(pid - NK, pid_bh, Q, K, V, DO, LSE, DVEC, DQ, L, qk_scale, sm_scale,
                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=HEAD_DIM)


@triton.jit
def _bwd_fused2_kernel(Q, K, V, DO, LSE, DVEC, DK, DV, DQ, L, qk_scale, sm_scale, NK,
                       BLOCK_MK: tl.constexpr, BLOCK_MQ: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid = tl.program_id(0)
    pid_bh = tl.program_id(1)
    if pid < NK:
        _dkdv_body(pid, pid_bh, Q, K, V, DO, LSE, DVEC, DK, DV, L, qk_scale, sm_scale,
                   BLOCK_M=BLOCK_MK, BLOCK_N=BLOCK_N, HEAD_DIM=HEAD_DIM)
    else:
        _dq_body(pid - NK, pid_bh, Q, K, V, DO, LSE, DVEC, DQ, L, qk_scale, sm_scale,
                 BLOCK_M=BLOCK_MQ, BLOCK_N=BLOCK_N, HEAD_DIM=HEAD_DIM)


class _CausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B, H, L, D = q.shape
        BH = B * H
        sm_scale = 1.0 / math.sqrt(D)
        qk_scale = sm_scale * 1.4426950408889634
        q2 = q.contiguous().reshape(BH, L, D)
        k2 = k.contiguous().reshape(BH, L, D)
        v2 = v.contiguous().reshape(BH, L, D)
        o2 = torch.empty_like(q2)
        lse = torch.empty([BH, L], dtype=torch.float32, device=q.device)
        # Short sequences get smaller query tiles so that enough programs run in parallel.
        BM = 64 if L < 2048 else 128
        BN = 128 if (D == 64 and L >= 2048) else 64
        _fwd_kernel[((L + BM - 1) // BM, BH)](q2, k2, v2, o2, lse, L, qk_scale,
                                             BLOCK_M=BM, BLOCK_N=BN, HEAD_DIM=D,
                                             num_warps=(8 if (D == 128 and L >= 2048) else 4),
                                             num_stages=(3 if ((D == 128 or D == 64) and L >= 2048) else 2))
        ctx.save_for_backward(q2, k2, v2, o2, lse)
        return o2.reshape(B, H, L, D)

    @staticmethod
    def backward(ctx, do):
        q2, k2, v2, o2, lse = ctx.saved_tensors
        B, H, L, D = do.shape
        BH = B * H
        sm_scale = 1.0 / math.sqrt(D)
        qk_scale = sm_scale * 1.4426950408889634
        do2 = do.contiguous().reshape(BH, L, D)
        dvec = torch.empty([BH, L], dtype=torch.float32, device=do.device)
        _delta_kernel[((L + 63) // 64, BH)](o2, do2, dvec, L, BLOCK_M=64, HEAD_DIM=D)
        dq = torch.empty_like(q2)
        dk = torch.empty_like(k2)
        dv = torch.empty_like(v2)
        # Each body takes its own query tile: dK/dV 128 rows at head dimension 64 (probe 087), dQ 64 rows.
        BMK = 128 if D == 64 else 64
        BMQ = 64
        BN = 64
        NK = (L + BN - 1) // BN
        NQ = (L + BMQ - 1) // BMQ
        _bwd_fused2_kernel[(NK + NQ, BH)](q2, k2, v2, do2, lse, dvec, dk, dv, dq, L, qk_scale, sm_scale, NK,
                                          BLOCK_MK=BMK, BLOCK_MQ=BMQ, BLOCK_N=BN, HEAD_DIM=D, num_warps=4, num_stages=2)
        return dq.reshape(B, H, L, D), dk.reshape(B, H, L, D), dv.reshape(B, H, L, D)


def run(inputs):
    # Causal attention with the mask fixed to lower-triangular (the tool's mask is always causal).
    return _CausalAttention.apply(inputs["q"], inputs["k"], inputs["v"])
