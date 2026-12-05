import torch
import triton
import triton.language as tl

# Query tile rows (BM) and key tile columns (BN). 64x64 tiles match the mask
# granularity (block widths 64 and 128), so block-structured masks produce no
# partially covered tiles; partial tiles are still handled element-wise.
BM = 64
BN = 64
LOG2E = 1.4426950408889634


@triton.jit
def _occ(MASK, OCC, PART, T, NKT, BM_: tl.constexpr, BN_: tl.constexpr):
    # One program per (query tile, key tile): record whether the tile holds any
    # allowed entry and whether it is only partially allowed.
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    r = pi * BM_ + tl.arange(0, BM_)
    c = pj * BN_ + tl.arange(0, BN_)
    x = tl.load(MASK + r[:, None] * T + c[None, :])
    hits = tl.sum(tl.sum((x != 0).to(tl.int32), 1), 0)
    occ = hits > 0
    full = hits == BM_ * BN_
    tl.store(OCC + pi * NKT + pj, occ.to(tl.int32))
    tl.store(PART + pi * NKT + pj, (occ & (full == 0)).to(tl.int32))


@triton.jit
def _pack_k(OCC, PART, ENC, CNT, N, S0, S1, NP: tl.constexpr):
    # One program per row: compact the non-empty entries to the front of ENC
    # (entry = index * 2 + partial flag), keeping ascending order.
    r = tl.program_id(0)
    j = tl.arange(0, NP)
    inb = j < N
    flag = tl.load(OCC + r * S0 + j * S1, mask=inb, other=0) != 0
    part = tl.load(PART + r * S0 + j * S1, mask=inb, other=0)
    pos = tl.cumsum(flag.to(tl.int32), 0) - 1
    tl.store(ENC + r * NP + pos, j * 2 + part, mask=flag)
    tl.store(CNT + r, tl.sum(flag.to(tl.int32), 0))


@triton.jit
def _delta_k(DO, O, DELTA, D: tl.constexpr, BM_: tl.constexpr):
    # delta[row] = sum_d dO * O, over flattened rows (bh * Tp + t).
    pid = tl.program_id(0)
    rows = pid * BM_ + tl.arange(0, BM_)
    offs_d = tl.arange(0, D)
    x = tl.load(DO + rows[:, None] * D + offs_d[None, :]).to(tl.float32)
    y = tl.load(O + rows[:, None] * D + offs_d[None, :]).to(tl.float32)
    tl.store(DELTA + rows, tl.sum(x * y, 1))


@triton.jit
def _fwd(Q, K, V, O, L, IDX, CNT, MASK, T, NK, qk_scale,
         D: tl.constexpr, BM_: tl.constexpr, BN_: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM_ + tl.arange(0, BM_)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < T
    base = bh * T * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    m_i = tl.full((BM_,), -1.0e30, tl.float32)
    l_i = tl.zeros((BM_,), tl.float32)
    acc = tl.zeros((BM_, D), tl.float32)
    cnt = tl.load(CNT + pid_m)
    for t in range(0, cnt):
        e = tl.load(IDX + pid_m * NK + t)
        j = e >> 1
        part = (e & 1) == 1
        offs_n = j * BN_ + tl.arange(0, BN_)
        col_ok = offs_n < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=col_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        inb = row_ok[:, None] & col_ok[None, :]
        mm = tl.load(MASK + offs_m[:, None] * T + offs_n[None, :], mask=inb & part, other=0)
        allowed = tl.where(part, mm != 0, inb)
        s = tl.where(allowed, s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=col_ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    l_i = tl.maximum(l_i, 1.0e-30)
    o = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], o.to(tl.bfloat16), mask=row_ok[:, None])
    tl.store(L + bh * T + offs_m, m_i + tl.log2(l_i), mask=row_ok)


@triton.jit
def _bwd_dq(Q, K, V, DO, L, DELTA, DQ, IDX, CNT, MASK, T, NK, qk_scale, sm_scale,
            D: tl.constexpr, BM_: tl.constexpr, BN_: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM_ + tl.arange(0, BM_)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < T
    base = bh * T * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    lse = tl.load(L + bh * T + offs_m, mask=row_ok, other=0.0)
    delta = tl.load(DELTA + bh * T + offs_m, mask=row_ok, other=0.0)
    dq = tl.zeros((BM_, D), tl.float32)
    cnt = tl.load(CNT + pid_m)
    for t in range(0, cnt):
        e = tl.load(IDX + pid_m * NK + t)
        j = e >> 1
        part = (e & 1) == 1
        offs_n = j * BN_ + tl.arange(0, BN_)
        col_ok = offs_n < T
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=col_ok[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=col_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        inb = row_ok[:, None] & col_ok[None, :]
        mm = tl.load(MASK + offs_m[:, None] * T + offs_n[None, :], mask=inb & part, other=0)
        allowed = tl.where(part, mm != 0, inb)
        s = tl.where(allowed, s, -1.0e30)
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm_scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=row_ok[:, None])


@triton.jit
def _bwd_dkv(Q, K, V, DO, L, DELTA, DK, DV, IDX, CNT, MASK, T, NQ, qk_scale, sm_scale,
             D: tl.constexpr, BM_: tl.constexpr, BN_: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    offs_n = pid_n * BN_ + tl.arange(0, BN_)
    offs_d = tl.arange(0, D)
    col_ok = offs_n < T
    base = bh * T * D
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=col_ok[:, None], other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=col_ok[:, None], other=0.0)
    dk = tl.zeros((BN_, D), tl.float32)
    dv = tl.zeros((BN_, D), tl.float32)
    cnt = tl.load(CNT + pid_n)
    for t in range(0, cnt):
        e = tl.load(IDX + pid_n * NQ + t)
        i = e >> 1
        part = (e & 1) == 1
        offs_m = i * BM_ + tl.arange(0, BM_)
        row_ok = offs_m < T
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
        lse = tl.load(L + bh * T + offs_m, mask=row_ok, other=0.0)
        delta = tl.load(DELTA + bh * T + offs_m, mask=row_ok, other=0.0)
        st = tl.dot(k, tl.trans(q)) * qk_scale
        inb = col_ok[:, None] & row_ok[None, :]
        mm = tl.load(MASK + offs_m[None, :] * T + offs_n[:, None], mask=inb & part, other=0)
        allowed = tl.where(part, mm != 0, inb)
        st = tl.where(allowed, st, -1.0e30)
        pt = tl.exp2(st - lse[None, :])
        dv += tl.dot(pt.to(tl.bfloat16), do)
        dpt = tl.dot(v, tl.trans(do))
        dst = pt * (dpt - delta[None, :])
        dk += tl.dot(dst.to(tl.bfloat16), q)
    dk = dk * sm_scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=col_ok[:, None])
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=col_ok[:, None])


def _plan(mask_u8, Tp):
    # Builds the tile occupancy and compacted tile lists for rows (queries) and
    # columns (keys). Everything stays on the GPU, so no host synchronisation.
    nq = Tp // BM
    nk = Tp // BN
    dev = mask_u8.device
    occ = torch.empty((nq, nk), dtype=torch.int32, device=dev)
    part = torch.empty((nq, nk), dtype=torch.int32, device=dev)
    _occ[(nq, nk)](mask_u8, occ, part, Tp, nk, BM_=BM, BN_=BN)
    NP = 1
    while NP < max(nq, nk):
        NP *= 2
    enc = torch.empty((nq, NP), dtype=torch.int32, device=dev)
    cnt = torch.empty((nq,), dtype=torch.int32, device=dev)
    _pack_k[(nq,)](occ, part, enc, cnt, nk, nk, 1, NP=NP)
    encT = torch.empty((nk, NP), dtype=torch.int32, device=dev)
    cntT = torch.empty((nk,), dtype=torch.int32, device=dev)
    _pack_k[(nk,)](occ, part, encT, cntT, nq, 1, nk, NP=NP)
    return enc, cnt, encT, cntT, NP


def _pad(x, Tp):
    # Zero-pad the sequence axis to Tp (a multiple of BM) so kernels see aligned strides.
    B, H, T, D = x.shape
    out = torch.zeros((B, H, Tp, D), dtype=x.dtype, device=x.device)
    out[:, :, :T] = x
    return out


class _BlockAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, T, D = q.shape
        BH = B * H
        Tp = ((T + BM - 1) // BM) * BM
        if Tp != T:
            qp = _pad(q, Tp)
            kp = _pad(k, Tp)
            vp = _pad(v, Tp)
            mp = torch.zeros((Tp, Tp), dtype=torch.bool, device=q.device)
            mp[:T, :T] = mask
        else:
            qp, kp, vp, mp = q, k, v, mask
        mask_u8 = mp.contiguous().view(torch.uint8)
        enc, cnt, encT, cntT, NP = _plan(mask_u8, Tp)
        nq = Tp // BM
        nk = Tp // BN
        sm_scale = 1.0 / (D ** 0.5)
        qk_scale = sm_scale * LOG2E
        op = torch.empty_like(qp)
        lse = torch.empty((BH, Tp), dtype=torch.float32, device=q.device)
        _fwd[(nq, BH)](qp, kp, vp, op, lse, enc, cnt, mask_u8, Tp, NP, qk_scale,
                       D=D, BM_=BM, BN_=BN, num_warps=4, num_stages=2)
        ctx.save_for_backward(qp, kp, vp, op, lse, enc, cnt, encT, cntT, mask_u8)
        if Tp != T:
            return op[:, :, :T].contiguous()
        return op

    @staticmethod
    def backward(ctx, do):
        qp, kp, vp, op, lse, enc, cnt, encT, cntT, mask_u8 = ctx.saved_tensors
        B, H, T, D = do.shape
        Tp = qp.shape[2]
        nq = Tp // BM
        nk = Tp // BN
        BH = B * H
        if Tp != T:
            dop = _pad(do.contiguous(), Tp)
        else:
            dop = do.contiguous()
        delta = torch.empty((BH, Tp), dtype=torch.float32, device=qp.device)
        _delta_k[(BH * Tp // BM,)](dop, op, delta, D=D, BM_=BM, num_warps=4)
        sm_scale = 1.0 / (D ** 0.5)
        qk_scale = sm_scale * LOG2E
        dq = torch.empty_like(qp)
        dk = torch.empty_like(kp)
        dv = torch.empty_like(vp)
        NP = enc.shape[1]
        _bwd_dq[(nq, BH)](qp, kp, vp, dop, lse, delta, dq, enc, cnt, mask_u8, Tp, NP, qk_scale, sm_scale,
                          D=D, BM_=BM, BN_=BN, num_warps=4, num_stages=2)
        _bwd_dkv[(nk, BH)](qp, kp, vp, dop, lse, delta, dk, dv, encT, cntT, mask_u8, Tp, NP, qk_scale, sm_scale,
                           D=D, BM_=BM, BN_=BN, num_warps=4, num_stages=2)
        if Tp != T:
            return dq[:, :, :T].contiguous(), dk[:, :, :T].contiguous(), dv[:, :, :T].contiguous(), None
        return dq, dk, dv, None


def run(inputs):
    q = inputs['q'].contiguous()
    k = inputs['k'].contiguous()
    v = inputs['v'].contiguous()
    mask = inputs['mask'].contiguous()
    return _BlockAttention.apply(q, k, v, mask)
