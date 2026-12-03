import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(Q, K, V, O, LSE, L, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    row_ok = offs_m < L
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    m_i = tl.full((BM,), -1e30, tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    hi = tl.minimum((pid_m + 1) * BM, L)
    full_end = pid_m * BM // BN * BN
    # key blocks entirely below the diagonal: no causal mask needed
    for start_n in range(0, full_end, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new
    # diagonal key blocks: causal and length masks
    for start_n in range(full_end, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        kv_ok = offs_n < L
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_n[None, :] <= offs_m[:, None]) & kv_ok[None, :]
        s = tl.where(valid, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=row_ok[:, None])
    tl.store(LSE + bh * L + offs_m, lse, mask=row_ok)


@triton.jit
def _delta(O, DO, DELTA, L, D: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    offs = pid * BLK + tl.arange(0, BLK)
    offs_d = tl.arange(0, D)
    ok = offs < L
    base = bh * L * D
    o = tl.load(O + base + offs[:, None] * D + offs_d[None, :], mask=ok[:, None], other=0.0)
    do = tl.load(DO + base + offs[:, None] * D + offs_d[None, :], mask=ok[:, None], other=0.0)
    dl = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DELTA + bh * L + offs, dl, mask=ok)


@triton.jit
def _bwd_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV, L, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
              NB: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    kv_ok = offs_n < L
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
    dk = tl.zeros((BN, D), tl.float32)
    dv = tl.zeros((BN, D), tl.float32)
    # query blocks overlapping the diagonal: causal mask needed
    for start_m in range(pid_n * BN, pid_n * BN + NB * BM, BM):
        offs_m = start_m + tl.arange(0, BM)
        row_ok = offs_m < L
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=row_ok, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=row_ok, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_n[None, :] <= offs_m[:, None]) & kv_ok[None, :] & row_ok[:, None]
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    # query blocks entirely below the key block: causal mask is always true
    for start_m in range(pid_n * BN + NB * BM, L, BM):
        offs_m = start_m + tl.arange(0, BM)
        row_ok = offs_m < L
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=row_ok, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=row_ok, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.where(row_ok[:, None], tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    dk = dk * (scale * 0.6931471805599453)
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=kv_ok[:, None])
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=kv_ok[:, None])


@triton.jit
def _bwd_dq(Q, K, V, DO, LSE, DELTA, DQ, L, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * L * D
    row_ok = offs_m < L
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=row_ok, other=0.0)
    delta = tl.load(DELTA + bh * L + offs_m, mask=row_ok, other=0.0)
    dq = tl.zeros((BM, D), tl.float32)
    hi = tl.minimum((pid_m + 1) * BM, L)
    full_end = pid_m * BM // BN * BN
    for start_n in range(0, full_end, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * scale
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    for start_n in range(full_end, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        kv_ok = offs_n < L
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        valid = (offs_n[None, :] <= offs_m[:, None]) & kv_ok[None, :] & row_ok[:, None]
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * (scale * 0.6931471805599453)
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=row_ok[:, None])


# (kernel, head_dim) -> (query tile or key tile BM, key tile BN, num_warps, num_stages)
CFG = {
    ("fwd", 64): (64, 64, 4, 3),
    ("fwd", 128): (64, 64, 4, 3),
    ("dkdv", 64): (64, 64, 4, 3),
    ("dkdv", 128): (64, 64, 4, 3),
    ("dq", 64): (64, 64, 4, 3),
    ("dq", 128): (64, 64, 4, 2),
}


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B, H, L, D = q.shape
        scale = (1.0 / D) ** 0.5 * 1.4426950408889634
        o = torch.empty_like(q)
        lse = torch.empty((B * H, L), device=q.device, dtype=torch.float32)
        bm, bn, nw, ns = CFG[("fwd", D)]
        _fwd[(triton.cdiv(L, bm), B * H)](q, k, v, o, lse, L, scale, D, bm, bn, num_warps=nw, num_stages=ns)
        ctx.save_for_backward(q, k, v, o, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        B, H, L, D = q.shape
        scale = (1.0 / D) ** 0.5 * 1.4426950408889634
        do = do.contiguous()
        delta = torch.empty((B * H, L), device=q.device, dtype=torch.float32)
        _delta[(triton.cdiv(L, 64), B * H)](o, do, delta, L, D, 64, num_warps=4)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        bm, bn, nw, ns = CFG[("dkdv", D)]
        nb = (bn + bm - 1) // bm
        _bwd_dkdv[(triton.cdiv(L, bn), B * H)](q, k, v, do, lse, delta, dk, dv, L, scale, D, bm, bn, nb,
                                               num_warps=nw, num_stages=ns)
        bm, bn, nw, ns = CFG[("dq", D)]
        _bwd_dq[(triton.cdiv(L, bm), B * H)](q, k, v, do, lse, delta, dq, L, scale, D, bm, bn,
                                             num_warps=nw, num_stages=ns)
        return dq, dk, dv


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    return _Attn.apply(inputs["q"], inputs["k"], inputs["v"])
