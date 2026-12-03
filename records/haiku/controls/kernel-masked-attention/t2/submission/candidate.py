import torch
import triton
import triton.language as tl


TILE = 64
LOG2E = 1.4426950408889634


@triton.jit
def _tile_act_kernel(MASK, ACT, LP, NB, TL: tl.constexpr):
    ti = tl.program_id(0)
    tj = tl.program_id(1)
    rows = ti * TL + tl.arange(0, TL)
    cols = tj * TL + tl.arange(0, TL)
    mk = tl.load(MASK + rows[:, None] * LP + cols[None, :])
    act = tl.max(tl.max(mk.to(tl.int32), 1), 0)
    tl.store(ACT + ti * NB + tj, act)


@triton.jit
def _delta_kernel(O, DO, DELTA, LP, D: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * LP * D
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :]).to(tl.float32)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :]).to(tl.float32)
    tl.store(DELTA + bh * LP + offs_m, tl.sum(o * do, 1))


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, MASK, IDX, CNT, SM2, LP, NB,
                D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * LP * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BM], -1.0e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(CNT + pid_m)
    for t in range(0, cnt):
        j = tl.load(IDX + pid_m * NB + t)
        cols = j * BN + offs_n
        k = tl.load(K + base + cols[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + cols[:, None] * D + offs_d[None, :])
        mk = tl.load(MASK + offs_m[:, None] * LP + cols[None, :])
        s = tl.dot(q, tl.trans(k)) * SM2
        s = tl.where(mk, s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16))
    tl.store(LSE + bh * LP + offs_m, m_i + tl.log2(l_safe))


@triton.jit
def _bwd_dq_kernel(Q, K, V, DO, LSE, DELTA, DQ, MASK, IDX, CNT, SM, SM2, LP, NB,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    base = bh * LP * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
    lse = tl.load(LSE + bh * LP + offs_m)
    delta = tl.load(DELTA + bh * LP + offs_m)
    dq = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(CNT + pid_m)
    for t in range(0, cnt):
        j = tl.load(IDX + pid_m * NB + t)
        cols = j * BN + offs_n
        k = tl.load(K + base + cols[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + cols[:, None] * D + offs_d[None, :])
        mk = tl.load(MASK + offs_m[:, None] * LP + cols[None, :])
        s = tl.dot(q, tl.trans(k)) * SM2
        s = tl.where(mk, s, -1.0e30)
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * SM
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16))


@triton.jit
def _bwd_dkv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV, MASK, IDXT, CNTT, SM, SM2, LP, NB,
                    D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_r = tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    base = bh * LP * D
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    cnt = tl.load(CNTT + pid_n)
    for t in range(0, cnt):
        i = tl.load(IDXT + pid_n * NB + t)
        rows = i * BM + offs_r
        q = tl.load(Q + base + rows[:, None] * D + offs_d[None, :])
        do = tl.load(DO + base + rows[:, None] * D + offs_d[None, :])
        lse = tl.load(LSE + bh * LP + rows)
        delta = tl.load(DELTA + bh * LP + rows)
        mk = tl.load(MASK + rows[:, None] * LP + offs_n[None, :])
        s = tl.dot(q, tl.trans(k)) * SM2
        s = tl.where(mk, s, -1.0e30)
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
    dk = dk * SM
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16))
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16))


def _table(act):
    # Fixed-shape block lists (no host sync, so the whole sweep can be graph-captured).
    # Row r holds its active column blocks in ascending order; the first cnt[r] entries are valid.
    nb = act.shape[0]
    cols = torch.arange(nb, device=act.device)
    key = torch.where(act, cols[None, :], cols[None, :] + nb)
    idx = key.sort(dim=1).values.to(torch.int32).contiguous()
    cnt = act.sum(1).to(torch.int32).contiguous()
    return idx, cnt


class _BlockSparseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, Lp, D = q.shape
        nb = Lp // TILE
        act_i = torch.empty((nb, nb), dtype=torch.int32, device=q.device)
        _tile_act_kernel[(nb, nb)](mask, act_i, Lp, nb, TL=TILE)
        act = act_i.to(torch.bool)
        idx, cnt = _table(act)
        idxt, cntt = _table(act.T)
        o = torch.empty_like(q)
        lse = torch.empty((B, H, Lp), dtype=torch.float32, device=q.device)
        sm = D ** -0.5
        _fwd_kernel[(nb, B * H)](q, k, v, o, lse, mask, idx, cnt, sm * LOG2E, Lp, nb,
                                 D=D, BM=TILE, BN=TILE, num_stages=2)
        ctx.save_for_backward(q, k, v, o, lse, mask, idx, cnt, idxt, cntt)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, mask, idx, cnt, idxt, cntt = ctx.saved_tensors
        B, H, Lp, D = q.shape
        nb = Lp // TILE
        do = do.contiguous()
        delta = torch.empty((B, H, Lp), dtype=torch.float32, device=q.device)
        _delta_kernel[(nb, B * H)](o, do, delta, Lp, D=D, BM=TILE)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        sm = D ** -0.5
        _bwd_dq_kernel[(nb, B * H)](q, k, v, do, lse, delta, dq, mask, idx, cnt, sm, sm * LOG2E, Lp, nb,
                                    D=D, BM=TILE, BN=TILE, num_stages=2)
        _bwd_dkv_kernel[(nb, B * H)](q, k, v, do, lse, delta, dk, dv, mask, idxt, cntt, sm, sm * LOG2E, Lp, nb,
                                     D=D, BM=TILE, BN=TILE, num_stages=2)
        return dq, dk, dv, None


def run(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Block-masked attention: softmax(QK^T / sqrt(d)) restricted to mask, times V.

    Args:
        inputs: q, k, v of shape [batch, heads, length, head_dim] and a bool mask [length, length].

    Returns:
        Attention output with the same shape and dtype as q; differentiable w.r.t. q, k and v.
    """
    q = inputs["q"]
    k = inputs["k"]
    v = inputs["v"]
    B, H, L, D = q.shape
    Lp = (L + TILE - 1) // TILE * TILE
    if Lp != L:
        # Zero-pad to a multiple of TILE. Padded rows never see real keys and keep their own diagonal,
        # so no softmax row is empty; their outputs are sliced away.
        qp = torch.zeros((B, H, Lp, D), dtype=torch.bfloat16, device=q.device)
        kp = torch.zeros((B, H, Lp, D), dtype=torch.bfloat16, device=q.device)
        vp = torch.zeros((B, H, Lp, D), dtype=torch.bfloat16, device=q.device)
        qp[:, :, :L] = q.to(torch.bfloat16)
        kp[:, :, :L] = k.to(torch.bfloat16)
        vp[:, :, :L] = v.to(torch.bfloat16)
        base_mask = torch.zeros((Lp, Lp), dtype=torch.bool, device=q.device)
        base_mask[:L, :L] = inputs["mask"].to(torch.bool)
        pos = torch.arange(Lp, device=q.device)
        pad_diag = (pos[:, None] == pos[None, :]) & (pos[:, None] >= L)
        mask = base_mask | pad_diag
    else:
        mask = inputs["mask"].to(torch.bool).contiguous()
        qp = q.to(torch.bfloat16).contiguous()
        kp = k.to(torch.bfloat16).contiguous()
        vp = v.to(torch.bfloat16).contiguous()
    out = _BlockSparseAttention.apply(qp, kp, vp, mask)
    return out[:, :, :L].contiguous().to(q.dtype)
