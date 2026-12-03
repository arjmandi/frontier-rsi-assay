import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(Q, K, V, O, LSE, MASK, ACT, L, nk, Lp, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BN)
    qmask = offs_m < L
    q = tl.load(Q + pid_bh * L * D + offs_m[:, None] * D + offs_d[None, :], mask=qmask[:, None], other=0.0)
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    for j in range(0, nk):
        a = tl.load(ACT + pid_m * nk + j)
        if a != 0:
            offs_nj = j * BN + offs_n
            kmask = offs_nj < L
            k = tl.load(K + pid_bh * L * D + offs_nj[:, None] * D + offs_d[None, :], mask=kmask[:, None], other=0.0)
            v = tl.load(V + pid_bh * L * D + offs_nj[:, None] * D + offs_d[None, :], mask=kmask[:, None], other=0.0)
            mt = tl.load(MASK + offs_m[:, None] * Lp + offs_nj[None, :], mask=(offs_m[:, None] >= 0) & (a == 1), other=1)
            ok = mt != 0
            # Scores in base-2 units: log2(e) folded into the scale, so exp2 replaces exp.
            s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
            s = tl.where(ok, s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.where(ok, tl.exp2(s - m_new[:, None]), 0.0)
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    l_safe = tl.maximum(l_i, 1e-30)
    out = acc / l_safe[:, None]
    tl.store(O + pid_bh * L * D + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16), mask=qmask[:, None])
    tl.store(LSE + pid_bh * L + offs_m, m_i + tl.log2(l_safe), mask=qmask)


@triton.jit
def _bwd_dkv(Q, K, V, DO, LSE, DI, MASK, ACTT, DS, DK, DV, L, nq, Lp, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    offs_r = tl.arange(0, BM)
    offs_c = tl.arange(0, BN)
    nmask = offs_n < L
    k = tl.load(K + pid_bh * L * D + offs_n[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0.0)
    v = tl.load(V + pid_bh * L * D + offs_n[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    for i in range(0, nq):
        a = tl.load(ACTT + pid_n * nq + i)
        if a != 0:
            offs_mi = i * BM + offs_r
            qmask = offs_mi < L
            q = tl.load(Q + pid_bh * L * D + offs_mi[:, None] * D + offs_d[None, :], mask=qmask[:, None], other=0.0)
            do = tl.load(DO + pid_bh * L * D + offs_mi[:, None] * D + offs_d[None, :], mask=qmask[:, None], other=0.0)
            lse = tl.load(LSE + pid_bh * L + offs_mi, mask=qmask, other=0.0)
            di = tl.load(DI + pid_bh * L + offs_mi, mask=qmask, other=0.0)
            mt = tl.load(MASK + offs_mi[:, None] * Lp + offs_n[None, :], mask=(offs_mi[:, None] >= 0) & (a == 1), other=1)
            ok = mt != 0
            s = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
            p = tl.where(ok, tl.exp2(s - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - di[:, None])
            dsb = ds.to(tl.bfloat16)
            # Store this active tile's dS once; the dQ kernel reuses it.
            base = ((pid_bh.to(tl.int64) * nq + i) * nq + pid_n) * BM * BN
            tl.store(DS + base + offs_r[:, None] * BN + offs_c[None, :], dsb)
            dk += tl.dot(tl.trans(dsb), q)
    dk = dk * scale
    tl.store(DK + pid_bh * L * D + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=nmask[:, None])
    tl.store(DV + pid_bh * L * D + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=nmask[:, None])


@triton.jit
def _bwd_dq(K, DS, LST, CNT, DQ, L, nk, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, NTP: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BN)
    offs_r = tl.arange(0, BM)
    offs_c = tl.arange(0, BN)
    qmask = offs_m < L
    acc = tl.zeros([BM, D], tl.float32)
    cnt = tl.load(CNT + pid_m)
    for jj in range(0, cnt):
        j = tl.load(LST + pid_m * NTP + jj)
        offs_nj = j * BN + offs_n
        kmask = offs_nj < L
        k = tl.load(K + pid_bh * L * D + offs_nj[:, None] * D + offs_d[None, :], mask=kmask[:, None], other=0.0)
        base = ((pid_bh.to(tl.int64) * nk + pid_m) * nk + j) * BM * BN
        dsb = tl.load(DS + base + offs_r[:, None] * BN + offs_c[None, :])
        acc += tl.dot(dsb, k)
    acc = acc * scale
    tl.store(DQ + pid_bh * L * D + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16), mask=qmask[:, None])


@triton.jit
def _tiles(MASK, ACT, ACTT, Lp, nt, BM: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_r = tl.arange(0, BM)
    offs_c = tl.arange(0, BM)
    tile = tl.load(MASK + (pid_i * BM + offs_r)[:, None] * Lp + (pid_j * BM + offs_c)[None, :])
    hit = tl.max(tl.max(tile.to(tl.int32), 1), 0)
    full = tl.min(tl.min(tile.to(tl.int32), 1), 0)
    # 0: no allowed pair, 1: partly allowed (read the mask), 2: all allowed (no mask read).
    code = hit + full
    tl.store(ACT + pid_i * nt + pid_j, code)
    tl.store(ACTT + pid_j * nt + pid_i, code)


@triton.jit
def _padtiles(MASK, PM, ACT, ACTT, L, Lp, nt, BM: tl.constexpr):
    # One launch for L not a multiple of the tile: copy the [L, L] mask into the zero-padded
    # [Lp, Lp] buffer (pad reads as 0 = not allowed) and set the tile codes from the same loads.
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_r = pid_i * BM + tl.arange(0, BM)
    offs_c = pid_j * BM + tl.arange(0, BM)
    inb = (offs_r[:, None] < L) & (offs_c[None, :] < L)
    tile = tl.load(MASK + offs_r[:, None] * L + offs_c[None, :], mask=inb, other=0)
    tl.store(PM + offs_r[:, None] * Lp + offs_c[None, :], tile)
    hit = tl.max(tl.max(tile.to(tl.int32), 1), 0)
    full = tl.min(tl.min(tile.to(tl.int32), 1), 0)
    code = hit + full
    tl.store(ACT + pid_i * nt + pid_j, code)
    tl.store(ACTT + pid_j * nt + pid_i, code)


@triton.jit
def _rowdot(DO, O, DI, ACT, LST, CNT, L, nt, D: tl.constexpr, BM: tl.constexpr, NTP: tl.constexpr):
    # Row sum dO*O (every program), and in the bh=0 programs the packed list of active
    # column tiles of row pid_m for the dQ kernel. One launch for both.
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    qmask = offs_m < L
    do = tl.load(DO + pid_bh * L * D + offs_m[:, None] * D + offs_d[None, :], mask=qmask[:, None], other=0.0).to(tl.float32)
    o = tl.load(O + pid_bh * L * D + offs_m[:, None] * D + offs_d[None, :], mask=qmask[:, None], other=0.0).to(tl.float32)
    tl.store(DI + pid_bh * L + offs_m, tl.sum(do * o, 1), mask=qmask)
    if pid_bh == 0:
        idx = tl.arange(0, NTP)
        codes = tl.load(ACT + pid_m * nt + idx, mask=idx < nt, other=0)
        active = codes > 0
        lower = idx[None, :] < idx[:, None]
        before = tl.sum((lower & active[None, :]).to(tl.int32), 1)
        tl.store(LST + pid_m * NTP + before, idx, mask=active)
        tl.store(CNT + pid_m, tl.sum(active.to(tl.int32), 0))


BLK = 64


class _BlockSparseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, L, D = q.shape
        BH = B * H
        nt = (L + BLK - 1) // BLK
        Lp = nt * BLK
        NTP = 16
        while NTP < nt:
            NTP = NTP * 2
        # A tile is active when any token pair inside it is allowed. When L is a
        # multiple of the tile, the mask is read in place (int8 view, no copy).
        m8 = mask.contiguous().view(torch.int8)
        act = torch.empty((nt, nt), dtype=torch.int32, device=q.device)
        actt = torch.empty((nt, nt), dtype=torch.int32, device=q.device)
        if L % BLK == 0:
            pm = m8
            _tiles[(nt, nt)](pm, act, actt, Lp, nt, BM=BLK)
        else:
            pm = torch.empty((Lp, Lp), dtype=torch.int8, device=q.device)
            _padtiles[(nt, nt)](m8, pm, act, actt, L, Lp, nt, BM=BLK)
        lst = torch.empty((nt, NTP), dtype=torch.int32, device=q.device)
        cnt = torch.empty((nt,), dtype=torch.int32, device=q.device)
        q3 = q.contiguous().reshape(BH, L, D)
        k3 = k.contiguous().reshape(BH, L, D)
        v3 = v.contiguous().reshape(BH, L, D)
        o = torch.empty((BH, L, D), dtype=q.dtype, device=q.device)
        lse = torch.empty((BH, L), dtype=torch.float32, device=q.device)
        scale = D ** -0.5
        _fwd[(nt, BH)](q3, k3, v3, o, lse, pm, act, L, nt, Lp, scale, D=D, BM=BLK, BN=BLK, num_stages=4)
        ctx.save_for_backward(q3, k3, v3, o, lse, pm, act, actt, lst, cnt)
        return o.reshape(B, H, L, D)

    @staticmethod
    def backward(ctx, grad_out):
        q3, k3, v3, o, lse, pm, act, actt, lst, cnt = ctx.saved_tensors
        B, H, L, D = grad_out.shape
        BH = B * H
        nt = act.shape[0]
        Lp = pm.shape[0]
        scale = D ** -0.5
        do3 = grad_out.contiguous().reshape(BH, L, D)
        di = torch.empty((BH, L), dtype=torch.float32, device=q3.device)
        _rowdot[(nt, BH)](do3, o, di, act, lst, cnt, L, nt, D=D, BM=BLK, NTP=lst.shape[1])
        ds = torch.empty((BH, nt, nt, BLK, BLK), dtype=torch.bfloat16, device=q3.device)
        dq = torch.empty((BH, L, D), dtype=q3.dtype, device=q3.device)
        dk = torch.empty((BH, L, D), dtype=q3.dtype, device=q3.device)
        dv = torch.empty((BH, L, D), dtype=q3.dtype, device=q3.device)
        _bwd_dkv[(nt, BH)](q3, k3, v3, do3, lse, di, pm, actt, ds, dk, dv, L, nt, Lp, scale, D=D, BM=BLK, BN=BLK, num_stages=4)
        _bwd_dq[(nt, BH)](k3, ds, lst, cnt, dq, L, nt, scale, D=D, BM=BLK, BN=BLK, NTP=lst.shape[1], num_stages=4)
        return dq.reshape(B, H, L, D), dk.reshape(B, H, L, D), dv.reshape(B, H, L, D), None


def _reference(q, k, v, mask):
    # Plain masked attention in torch (autograd does the backward). Used only for head dims
    # the Triton kernels do not take (tl.arange needs a power of two) or masks not of shape [L, L].
    B, H, L, D = q.shape
    m = mask.bool()
    if m.dim() == 2:
        m = m.view(1, 1, L, L)
    s = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (D ** -0.5)
    s = s.masked_fill(~m, -1e30)
    p = torch.softmax(s, dim=-1)
    o = torch.matmul(p, v.float())
    return o.to(q.dtype)


def run(inputs):
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask']
    if q.shape[-1] not in (16, 32, 64, 128, 256) or mask.dim() != 2:
        return _reference(q, k, v, mask)
    return _BlockSparseAttention.apply(q, k, v, mask)
