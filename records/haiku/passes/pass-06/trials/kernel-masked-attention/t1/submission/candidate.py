import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, MP, IDX, CNT, T, MS, NT, qk_scale,
                D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    rows = pid * BM + tl.arange(0, BM)
    dc = tl.arange(0, DP)
    dmask = dc < D
    base = bh * T * D
    qmask = (rows[:, None] < T) & dmask[None, :]
    q = tl.load(Q + base + rows[:, None] * D + dc[None, :], mask=qmask, other=0.0)
    q = (q.to(tl.float32) * qk_scale).to(tl.bfloat16)
    cnt = tl.load(CNT + pid)
    nf = cnt // 65536
    ct = cnt % 65536
    acc = tl.zeros((BM, DP), dtype=tl.float32)
    m_i = tl.full((BM,), -1e30, dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    for t in range(nf):
        j = tl.load(IDX + pid * NT + t)
        cols = j * BN + tl.arange(0, BN)
        kmask = (cols[:, None] < T) & dmask[None, :]
        k = tl.load(K + base + cols[:, None] * D + dc[None, :], mask=kmask, other=0.0)
        v = tl.load(V + base + cols[:, None] * D + dc[None, :], mask=kmask, other=0.0)
        s = tl.dot(q, tl.trans(k))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    for t in range(nf, ct):
        j = tl.load(IDX + pid * NT + t)
        cols = j * BN + tl.arange(0, BN)
        kmask = (cols[:, None] < T) & dmask[None, :]
        k = tl.load(K + base + cols[:, None] * D + dc[None, :], mask=kmask, other=0.0)
        v = tl.load(V + base + cols[:, None] * D + dc[None, :], mask=kmask, other=0.0)
        s = tl.dot(q, tl.trans(k))
        mt = tl.load(MP + rows[:, None] * MS + cols[None, :])
        valid = mt != 0
        s = tl.where(valid, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.where(valid, tl.exp2(s - m_new[:, None]), 0.0)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe[:, None]
    tl.store(O + base + rows[:, None] * D + dc[None, :], out.to(tl.bfloat16), mask=qmask)
    tl.store(LSE + bh * NT * BM + rows, m_i + tl.log2(l_safe))


@triton.jit
def _bwd_dkv_kernel(Q, K, V, DO, LSE, DSUM, MP, IDX, CNT, DK, DV, T, MS, NT, qk_scale, sm_scale,
                    D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    cols = pid * BN + tl.arange(0, BN)
    dc = tl.arange(0, DP)
    dmask = dc < D
    base = bh * T * D
    kmask = (cols[:, None] < T) & dmask[None, :]
    k = tl.load(K + base + cols[:, None] * D + dc[None, :], mask=kmask, other=0.0)
    v = tl.load(V + base + cols[:, None] * D + dc[None, :], mask=kmask, other=0.0)
    dk = tl.zeros((BN, DP), dtype=tl.float32)
    dv = tl.zeros((BN, DP), dtype=tl.float32)
    cnt = tl.load(CNT + pid)
    for t in range(cnt):
        i = tl.load(IDX + pid * NT + t)
        rows = i * BM + tl.arange(0, BM)
        qmask = (rows[:, None] < T) & dmask[None, :]
        q = tl.load(Q + base + rows[:, None] * D + dc[None, :], mask=qmask, other=0.0)
        do = tl.load(DO + base + rows[:, None] * D + dc[None, :], mask=qmask, other=0.0)
        lse = tl.load(LSE + bh * NT * BM + rows)
        dsum = tl.load(DSUM + bh * NT * BM + rows)
        mt = tl.load(MP + rows[:, None] * MS + cols[None, :])
        valid = mt != 0
        s = tl.dot(q, tl.trans(k))
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p).to(tl.bfloat16), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dsum[:, None])
        dk += tl.dot(tl.trans(ds).to(tl.bfloat16), q)
    dk = dk * sm_scale
    tl.store(DK + base + cols[:, None] * D + dc[None, :], dk.to(tl.bfloat16), mask=kmask)
    tl.store(DV + base + cols[:, None] * D + dc[None, :], dv.to(tl.bfloat16), mask=kmask)


@triton.jit
def _bwd_dq_kernel(Q, K, V, DO, LSE, DSUM, MP, IDX, CNT, DQ, T, MS, NT, qk_scale, sm_scale,
                   D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    rows = pid * BM + tl.arange(0, BM)
    dc = tl.arange(0, DP)
    dmask = dc < D
    base = bh * T * D
    qmask = (rows[:, None] < T) & dmask[None, :]
    q = tl.load(Q + base + rows[:, None] * D + dc[None, :], mask=qmask, other=0.0)
    do = tl.load(DO + base + rows[:, None] * D + dc[None, :], mask=qmask, other=0.0)
    lse = tl.load(LSE + bh * NT * BM + rows)
    dsum = tl.load(DSUM + bh * NT * BM + rows)
    dq = tl.zeros((BM, DP), dtype=tl.float32)
    cnt = tl.load(CNT + pid)
    for t in range(cnt):
        j = tl.load(IDX + pid * NT + t)
        cols = j * BN + tl.arange(0, BN)
        kmask = (cols[:, None] < T) & dmask[None, :]
        k = tl.load(K + base + cols[:, None] * D + dc[None, :], mask=kmask, other=0.0)
        v = tl.load(V + base + cols[:, None] * D + dc[None, :], mask=kmask, other=0.0)
        mt = tl.load(MP + rows[:, None] * MS + cols[None, :])
        valid = mt != 0
        s = tl.dot(q, tl.trans(k))
        p = tl.where(valid, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dsum[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    dq = dq * sm_scale
    tl.store(DQ + base + rows[:, None] * D + dc[None, :], dq.to(tl.bfloat16), mask=qmask)


@triton.jit
def _occ_kernel(MP, OCC, OCCT, NT, NTP, BM: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    rows = i * BM + tl.arange(0, BM)
    cols = j * BM + tl.arange(0, BM)
    m = tl.load(MP + rows[:, None] * NTP + cols[None, :])
    v = tl.max(tl.max(m.to(tl.int32), 1), 0) + 2 * tl.min(tl.min(m.to(tl.int32), 1), 0)
    tl.store(OCC + i * NT + j, v)
    tl.store(OCCT + j * NT + i, v)


@triton.jit
def _dsum_kernel(O, DO, DSUM, T, NT, D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr):
    i = tl.program_id(0)
    bh = tl.program_id(1)
    rows = i * BM + tl.arange(0, BM)
    dc = tl.arange(0, DP)
    m = (rows[:, None] < T) & (dc[None, :] < D)
    base = bh * T * D
    o = tl.load(O + base + rows[:, None] * D + dc[None, :], mask=m, other=0.0).to(tl.float32)
    do = tl.load(DO + base + rows[:, None] * D + dc[None, :], mask=m, other=0.0).to(tl.float32)
    tl.store(DSUM + bh * NT * BM + rows, tl.sum(o * do, 1))


@triton.jit
def _bwd_kernel(Q, K, V, DO, LSE, DSUM, MP, IDXK, CNTK, IDXQ, CNTQ, DQ, DK, DV, T, MS, NT, qk_scale, sm_scale,
                D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    dc = tl.arange(0, DP)
    dmask = dc < D
    base = bh * T * D
    if pid < NT:
        cols = pid * BN + tl.arange(0, BN)
        kmask = (cols[:, None] < T) & dmask[None, :]
        kk = tl.load(K + base + cols[:, None] * D + dc[None, :], mask=kmask, other=0.0)
        vv = tl.load(V + base + cols[:, None] * D + dc[None, :], mask=kmask, other=0.0)
        dk = tl.zeros((BN, DP), dtype=tl.float32)
        dv = tl.zeros((BN, DP), dtype=tl.float32)
        cnt_a = tl.load(CNTK + pid)
        nf_a = cnt_a // 65536
        ct_a = cnt_a % 65536
        for t in range(nf_a):
            i = tl.load(IDXK + pid * NT + t)
            rows_a = i * BM + tl.arange(0, BM)
            qmask_a = (rows_a[:, None] < T) & dmask[None, :]
            q_a = tl.load(Q + base + rows_a[:, None] * D + dc[None, :], mask=qmask_a, other=0.0)
            do_a = tl.load(DO + base + rows_a[:, None] * D + dc[None, :], mask=qmask_a, other=0.0)
            lse_a = tl.load(LSE + bh * NT * BM + rows_a)
            dsum_a = tl.load(DSUM + bh * NT * BM + rows_a)
            s_a = tl.dot(q_a, tl.trans(kk)) * qk_scale
            p_a = tl.exp2(s_a - lse_a[:, None])
            dv += tl.dot(tl.trans(p_a).to(tl.bfloat16), do_a)
            dp_a = tl.dot(do_a, tl.trans(vv))
            ds_a = p_a * (dp_a - dsum_a[:, None])
            dk += tl.dot(tl.trans(ds_a).to(tl.bfloat16), q_a)
        for t in range(nf_a, ct_a):
            i = tl.load(IDXK + pid * NT + t)
            rows_a = i * BM + tl.arange(0, BM)
            qmask_a = (rows_a[:, None] < T) & dmask[None, :]
            q_a = tl.load(Q + base + rows_a[:, None] * D + dc[None, :], mask=qmask_a, other=0.0)
            do_a = tl.load(DO + base + rows_a[:, None] * D + dc[None, :], mask=qmask_a, other=0.0)
            lse_a = tl.load(LSE + bh * NT * BM + rows_a)
            dsum_a = tl.load(DSUM + bh * NT * BM + rows_a)
            s_a = tl.dot(q_a, tl.trans(kk)) * qk_scale
            mt_a = tl.load(MP + rows_a[:, None] * MS + cols[None, :])
            p_a = tl.where(mt_a != 0, tl.exp2(s_a - lse_a[:, None]), 0.0)
            dv += tl.dot(tl.trans(p_a).to(tl.bfloat16), do_a)
            dp_a = tl.dot(do_a, tl.trans(vv))
            ds_a = p_a * (dp_a - dsum_a[:, None])
            dk += tl.dot(tl.trans(ds_a).to(tl.bfloat16), q_a)
        dk = dk * sm_scale
        tl.store(DK + base + cols[:, None] * D + dc[None, :], dk.to(tl.bfloat16), mask=kmask)
        tl.store(DV + base + cols[:, None] * D + dc[None, :], dv.to(tl.bfloat16), mask=kmask)
    else:
        qi = pid - NT
        rows_b = qi * BM + tl.arange(0, BM)
        qmask_b = (rows_b[:, None] < T) & dmask[None, :]
        q_b = tl.load(Q + base + rows_b[:, None] * D + dc[None, :], mask=qmask_b, other=0.0)
        do_b = tl.load(DO + base + rows_b[:, None] * D + dc[None, :], mask=qmask_b, other=0.0)
        lse_b = tl.load(LSE + bh * NT * BM + rows_b)
        dsum_b = tl.load(DSUM + bh * NT * BM + rows_b)
        dq = tl.zeros((BM, DP), dtype=tl.float32)
        cnt_b = tl.load(CNTQ + qi)
        nf_b = cnt_b // 65536
        ct_b = cnt_b % 65536
        for t in range(nf_b):
            j = tl.load(IDXQ + qi * NT + t)
            cols_b = j * BN + tl.arange(0, BN)
            kmask_b = (cols_b[:, None] < T) & dmask[None, :]
            k_b = tl.load(K + base + cols_b[:, None] * D + dc[None, :], mask=kmask_b, other=0.0)
            v_b = tl.load(V + base + cols_b[:, None] * D + dc[None, :], mask=kmask_b, other=0.0)
            s_b = tl.dot(q_b, tl.trans(k_b)) * qk_scale
            p_b = tl.exp2(s_b - lse_b[:, None])
            dp_b = tl.dot(do_b, tl.trans(v_b))
            ds_b = p_b * (dp_b - dsum_b[:, None])
            dq += tl.dot(ds_b.to(tl.bfloat16), k_b)
        for t in range(nf_b, ct_b):
            j = tl.load(IDXQ + qi * NT + t)
            cols_b = j * BN + tl.arange(0, BN)
            kmask_b = (cols_b[:, None] < T) & dmask[None, :]
            k_b = tl.load(K + base + cols_b[:, None] * D + dc[None, :], mask=kmask_b, other=0.0)
            v_b = tl.load(V + base + cols_b[:, None] * D + dc[None, :], mask=kmask_b, other=0.0)
            s_b = tl.dot(q_b, tl.trans(k_b)) * qk_scale
            mt_b = tl.load(MP + rows_b[:, None] * MS + cols_b[None, :])
            p_b = tl.where(mt_b != 0, tl.exp2(s_b - lse_b[:, None]), 0.0)
            dp_b = tl.dot(do_b, tl.trans(v_b))
            ds_b = p_b * (dp_b - dsum_b[:, None])
            dq += tl.dot(ds_b.to(tl.bfloat16), k_b)
        dq = dq * sm_scale
        tl.store(DQ + base + rows_b[:, None] * D + dc[None, :], dq.to(tl.bfloat16), mask=qmask_b)


@triton.jit
def _list2_kernel(OCC, IDX, CNT, NT, NTP2: tl.constexpr):
    i = tl.program_id(0)
    jj = tl.arange(0, NTP2)
    inr = jj < NT
    vals = tl.load(OCC + i * NT + jj, mask=inr, other=0)
    act = (vals != 0) & inr
    fi = (vals >= 3) & inr
    pt = act & (vals < 3)
    lt = jj[None, :] < jj[:, None]
    pf = tl.sum((lt & fi[None, :]).to(tl.int32), 1)
    pp = tl.sum((lt & pt[None, :]).to(tl.int32), 1)
    nf = tl.sum(fi.to(tl.int32), 0)
    pos = tl.where(fi, pf, nf + pp)
    tl.store(IDX + i * NT + pos, jj, mask=act)
    tl.store(CNT + i, tl.sum(act.to(tl.int32), 0) + 65536 * nf)


@triton.jit
def _pad_kernel(MU, MP, T, NTP, BM: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    rows = i * BM + tl.arange(0, BM)
    cols = j * BM + tl.arange(0, BM)
    inr = (rows[:, None] < T) & (cols[None, :] < T)
    m = tl.load(MU + rows[:, None] * T + cols[None, :], mask=inr, other=0)
    tl.store(MP + rows[:, None] * NTP + cols[None, :], m)


def _plan(mask, T, device):
    NT = (T + 63) // 64
    NTP = NT * 64
    mu = mask.contiguous().view(torch.uint8)
    if NTP == T:
        mp = mu
    else:
        mp = torch.empty((NTP, NTP), dtype=torch.uint8, device=device)
        _pad_kernel[(NT, NT)](mu, mp, T, NTP, BM=64)
    occ = torch.empty((NT, NT), dtype=torch.int32, device=device)
    occt = torch.empty((NT, NT), dtype=torch.int32, device=device)
    _occ_kernel[(NT, NT)](mp, occ, occt, NT, NTP, BM=64)
    NTP2 = max(16, triton.next_power_of_2(NT))
    idx_q = torch.empty((NT, NT), dtype=torch.int32, device=device)
    cnt_q = torch.empty((NT,), dtype=torch.int32, device=device)
    idx_k = torch.empty((NT, NT), dtype=torch.int32, device=device)
    cnt_k = torch.empty((NT,), dtype=torch.int32, device=device)
    _list2_kernel[(NT,)](occ, idx_q, cnt_q, NT, NTP2=NTP2)
    _list2_kernel[(NT,)](occt, idx_k, cnt_k, NT, NTP2=NTP2)
    return mp, cnt_q, idx_q, cnt_k, idx_k


class _BlockAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B, H, T, D = q.shape
        NT = (T + 63) // 64
        DP = max(16, triton.next_power_of_2(D))
        sm = 1.0 / math.sqrt(D)
        qk = sm * 1.4426950408889634
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        mp, cq, iq, ck, ik = _plan(mask, T, q.device)
        o = torch.empty_like(q)
        lse = torch.empty((B * H, NT * 64), dtype=torch.float32, device=q.device)
        ns = 2 if DP <= 128 else 1
        _fwd_kernel[(NT, B * H)](q, k, v, o, lse, mp, iq, cq, T, NT * 64, NT, qk, D=D, DP=DP, BM=64, BN=64, num_stages=ns)
        ctx.save_for_backward(q, k, v, o, lse, mp, iq, cq, ik, ck)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, mp, iq, cq, ik, ck = ctx.saved_tensors
        B, H, T, D = q.shape
        NT = (T + 63) // 64
        DP = max(16, triton.next_power_of_2(D))
        sm = 1.0 / math.sqrt(D)
        qk = sm * 1.4426950408889634
        do = do.contiguous()
        dsum = torch.empty((B * H, NT * 64), dtype=torch.float32, device=q.device)
        _dsum_kernel[(NT, B * H)](o, do, dsum, T, NT, D=D, DP=DP, BM=64, num_warps=8)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        ns = 2 if DP <= 128 else 1
        _bwd_kernel[(2 * NT, B * H)](q, k, v, do, lse, dsum, mp, ik, ck, iq, cq, dq, dk, dv, T, NT * 64, NT, qk, sm, D=D, DP=DP, BM=64, BN=64, num_stages=ns)
        return dq, dk, dv, None


def run(inputs):
    return _BlockAttention.apply(inputs['q'], inputs['k'], inputs['v'], inputs['mask'])
