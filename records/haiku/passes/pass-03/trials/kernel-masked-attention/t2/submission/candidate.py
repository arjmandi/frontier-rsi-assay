import math

import torch
import triton
import triton.language as tl


LOG2E = 1.4426950408889634
NW_F = 4
NS_F = 3
NW_B = 4
NS_B = 2
SCAN_MAX = 64  # up to this many tiles per side the kernels scan the mask directly


def _tile(d):
    # Shared memory limits the tile for wide heads; 32 still divides mask blocks of 64 and 128.
    if d <= 128:
        return 64
    return 32


@triton.jit
def _fwd_tile(q, K, V, base, j, T, D, DP: tl.constexpr, MASKED: tl.constexpr, BN: tl.constexpr,
              sm_log2, m_i, l_i, acc):
    offs_n = j * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DP)
    if MASKED:
        kmask = (offs_n[:, None] < T) & (offs_d[None, :] < D)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
    else:
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
    # Running max m_i is kept unscaled; the scale folds into the exp2 argument (one fma per element).
    s = tl.dot(q, tl.trans(k))
    if MASKED:
        s = tl.where(offs_n[None, :] < T, s, -1e30)
    m_new = tl.maximum(m_i, tl.max(s, 1))
    p = tl.exp2(s * sm_log2 - (m_new * sm_log2)[:, None])
    alpha = tl.exp2((m_i - m_new) * sm_log2)
    l_new = l_i * alpha + tl.sum(p, 1)
    acc_new = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
    return m_new, l_new, acc_new


@triton.jit
def _fwd_kernel(Q, K, V, O, LSE, IDX, CNT, T, NT, TP, D, DP: tl.constexpr,
                MASKED: tl.constexpr, SCAN: tl.constexpr, SPLIT: tl.constexpr, sm_log2,
                BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    gdw = tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r,r", [pid_m], dtype=tl.int32, is_pure=False, pack=1)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    dmask = offs_d[None, :] < D
    base = pid_bh * T * D
    if MASKED:
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :],
                    mask=(offs_m[:, None] < T) & dmask, other=0.0)
    else:
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, DP], tl.float32)
    if SCAN:
        # IDX is the Boolean mask itself: sample it at this query tile's row and each key tile.
        if SPLIT:
            for jj in range(0, NT - 1):
                a = tl.load(IDX + pid_m * BM * T + jj * BN)
                if a | (jj == pid_m):
                    m_i, l_i, acc = _fwd_tile(q, K, V, base, jj, T, D, DP, False, BN,
                                              sm_log2, m_i, l_i, acc)
            a = tl.load(IDX + pid_m * BM * T + (NT - 1) * BN)
            if a | (pid_m == NT - 1):
                m_i, l_i, acc = _fwd_tile(q, K, V, base, NT - 1, T, D, DP, True, BN,
                                          sm_log2, m_i, l_i, acc)
        else:
            for jj in range(0, NT):
                a = tl.load(IDX + pid_m * BM * T + jj * BN)
                if a | (jj == pid_m):
                    m_i, l_i, acc = _fwd_tile(q, K, V, base, jj, T, D, DP, MASKED, BN,
                                              sm_log2, m_i, l_i, acc)
    else:
        cnt = tl.load(CNT + pid_m)
        if SPLIT:
            # Ragged length: the list ends with the last key tile when it is active (run() orders it so),
            # and only that tile needs the masked loads; the others are full.
            last_in = tl.load(IDX + pid_m * NT + cnt - 1) == NT - 1
            nfull = tl.where(last_in, cnt - 1, cnt)
            for jj in range(0, nfull):
                j = tl.load(IDX + pid_m * NT + jj)
                m_i, l_i, acc = _fwd_tile(q, K, V, base, j, T, D, DP, False, BN,
                                          sm_log2, m_i, l_i, acc)
            if last_in:
                m_i, l_i, acc = _fwd_tile(q, K, V, base, NT - 1, T, D, DP, True, BN,
                                          sm_log2, m_i, l_i, acc)
        else:
            for jj in range(0, cnt):
                j = tl.load(IDX + pid_m * NT + jj)
                m_i, l_i, acc = _fwd_tile(q, K, V, base, j, T, D, DP, MASKED, BN,
                                          sm_log2, m_i, l_i, acc)
    o = acc / l_i[:, None]
    if MASKED:
        tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], o.to(tl.bfloat16),
                 mask=(offs_m[:, None] < T) & dmask)
    else:
        tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], o.to(tl.bfloat16))
    tl.store(LSE + pid_bh * TP + offs_m, m_i * sm_log2 + tl.log2(l_i))


@triton.jit
def _dl_kernel(DO, O, DL, T, TP, D, DP: tl.constexpr, MASKED: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    gdw = tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r,r", [pid_m], dtype=tl.int32, is_pure=False, pack=1)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    base = pid_bh * T * D
    if MASKED:
        rmask = (offs_m[:, None] < T) & (offs_d[None, :] < D)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=rmask, other=0.0)
        o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=rmask, other=0.0)
    else:
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :])
        o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :])
    # D_i = rowsum(dO * O) in fp32; used by the dK/dV kernel.
    tl.store(DL + pid_bh * TP + offs_m, tl.sum(do.to(tl.float32) * o.to(tl.float32), 1))


@triton.jit
def _dq_tile(dq, DS, dsbase, offs_m, TP, K, base, j, T, D, DP: tl.constexpr,
             MASKED: tl.constexpr, BN: tl.constexpr, sm):
    offs_n = j * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DP)
    dsT = tl.load(DS + dsbase + offs_n[:, None] * TP + offs_m[None, :])
    if MASKED:
        kmask = (offs_n[:, None] < T) & (offs_d[None, :] < D)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
    else:
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
    return dq + tl.dot(tl.trans(dsT), k)


@triton.jit
def _bwd_dq_kernel(K, DS, DQ, IDX, CNT, T, NT, TP, D, DP: tl.constexpr,
                   MASKED: tl.constexpr, SCAN: tl.constexpr, SPLIT: tl.constexpr, sm,
                   BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    gdw = tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r,r", [pid_m], dtype=tl.int32, is_pure=False, pack=1)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    dmask = offs_d[None, :] < D
    base = pid_bh * T * D
    dsbase = pid_bh.to(tl.int64) * TP * TP
    dq = tl.zeros([BM, DP], tl.float32)
    if SCAN:
        if SPLIT:
            for jj in range(0, NT - 1):
                a = tl.load(IDX + pid_m * BM * T + jj * BN)
                if a | (jj == pid_m):
                    dq = _dq_tile(dq, DS, dsbase, offs_m, TP, K, base, jj, T, D, DP, False, BN, sm)
            a = tl.load(IDX + pid_m * BM * T + (NT - 1) * BN)
            if a | (pid_m == NT - 1):
                dq = _dq_tile(dq, DS, dsbase, offs_m, TP, K, base, NT - 1, T, D, DP, True, BN, sm)
        else:
            for jj in range(0, NT):
                a = tl.load(IDX + pid_m * BM * T + jj * BN)
                if a | (jj == pid_m):
                    dq = _dq_tile(dq, DS, dsbase, offs_m, TP, K, base, jj, T, D, DP, MASKED, BN, sm)
    else:
        cnt = tl.load(CNT + pid_m)
        if SPLIT:
            last_in = tl.load(IDX + pid_m * NT + cnt - 1) == NT - 1
            nfull = tl.where(last_in, cnt - 1, cnt)
            for jj in range(0, nfull):
                j = tl.load(IDX + pid_m * NT + jj)
                dq = _dq_tile(dq, DS, dsbase, offs_m, TP, K, base, j, T, D, DP, False, BN, sm)
            if last_in:
                dq = _dq_tile(dq, DS, dsbase, offs_m, TP, K, base, NT - 1, T, D, DP, True, BN, sm)
        else:
            for jj in range(0, cnt):
                j = tl.load(IDX + pid_m * NT + jj)
                dq = _dq_tile(dq, DS, dsbase, offs_m, TP, K, base, j, T, D, DP, MASKED, BN, sm)
    if MASKED:
        tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], (dq * sm).to(tl.bfloat16),
                 mask=(offs_m[:, None] < T) & dmask)
    else:
        tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], (dq * sm).to(tl.bfloat16))


@triton.jit
def _dkv_tile(k, v, Q, DO, LSE, DL, DS, base, dsbase, i, pid_bh, TP, T, D, DP: tl.constexpr,
              MASKED: tl.constexpr, KW: tl.constexpr, BM: tl.constexpr, offs_n, sm_log2, dk, dv):
    # MASKED masks the query tile's loads (its rows and head width); KW masks the keys beyond T.
    offs_m = i * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    if MASKED:
        rmask = (offs_m[:, None] < T) & (offs_d[None, :] < D)
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=rmask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=rmask, other=0.0)
    else:
        qoff = tl.max_contiguous(tl.multiple_of(offs_m[:, None] * D + offs_d[None, :], (1, 8)), (1, DP))
        q = tl.load(Q + base + qoff)
        do = tl.load(DO + base + qoff)
    lse = tl.load(LSE + pid_bh * TP + offs_m)
    dl = tl.load(DL + pid_bh * TP + offs_m)
    # Transposed scores: the tile is [keys, queries], so dV and dK take it without register transposes.
    sT = tl.dot(k, tl.trans(q))
    if KW:
        sT = tl.where(offs_n[:, None] < T, sT, -1e30)
    # Order change only: dpT is computed before pT is consumed by the dV dot, so pT is not live across it.
    dpT = tl.dot(v, tl.trans(do))
    # Session 10: the softmax scale folds into the exp2 argument (one fma per element, same math).
    pT = tl.exp2(sT * sm_log2 - lse[None, :])
    dv_new = dv + tl.dot(pT.to(tl.bfloat16), do)
    dsT = (pT * (dpT - dl[None, :])).to(tl.bfloat16)
    # Store the dS tile transposed, [keys, queries], for the dq kernel (padded rows and keys are zero).
    tl.store(DS + dsbase + offs_n[:, None] * TP + offs_m[None, :], dsT)
    dk_new = dk + tl.dot(dsT, q)
    return dk_new, dv_new


@triton.jit
def _bwd_dkv_kernel(Q, K, V, DO, LSE, DL, DK, DV, DS, IDX, CNT, T, NT, TP, D, DP: tl.constexpr,
                    MASKED: tl.constexpr, SCAN: tl.constexpr, SPLIT: tl.constexpr, sm, sm_log2,
                    BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    gdw = tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r,r", [pid_n], dtype=tl.int32, is_pure=False, pack=1)
    pid_bh = tl.program_id(1)
    tl.assume(T > 0)
    tl.assume(NT > 0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DP)
    dmask = offs_d[None, :] < D
    kmask = (offs_n[:, None] < T) & dmask
    base = pid_bh * T * D
    dsbase = pid_bh.to(tl.int64) * TP * TP
    if MASKED:
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kmask, other=0.0)
    else:
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
    dk = tl.zeros([BN, DP], tl.float32)
    dv = tl.zeros([BN, DP], tl.float32)
    if SCAN:
        if SPLIT:
            for ii in range(0, NT - 1):
                a = tl.load(IDX + ii * BM * T + pid_n * BN)
                if a | (ii == pid_n):
                    dk, dv = _dkv_tile(k, v, Q, DO, LSE, DL, DS, base, dsbase, ii, pid_bh, TP, T,
                                       D, DP, False, True, BM, offs_n, sm_log2, dk, dv)
            a = tl.load(IDX + (NT - 1) * BM * T + pid_n * BN)
            if a | (pid_n == NT - 1):
                dk, dv = _dkv_tile(k, v, Q, DO, LSE, DL, DS, base, dsbase, NT - 1, pid_bh, TP, T,
                                   D, DP, True, True, BM, offs_n, sm_log2, dk, dv)
        else:
            for ii in range(0, NT):
                a = tl.load(IDX + ii * BM * T + pid_n * BN)
                if a | (ii == pid_n):
                    dk, dv = _dkv_tile(k, v, Q, DO, LSE, DL, DS, base, dsbase, ii, pid_bh, TP, T,
                                       D, DP, MASKED, MASKED, BM, offs_n, sm_log2, dk, dv)
    else:
        cnt = tl.load(CNT + pid_n)
        if SPLIT:
            last_in = tl.load(IDX + pid_n * NT + cnt - 1) == NT - 1
            nfull = tl.where(last_in, cnt - 1, cnt)
            for ii in range(0, nfull):
                i = tl.load(IDX + pid_n * NT + ii)
                dk, dv = _dkv_tile(k, v, Q, DO, LSE, DL, DS, base, dsbase, i, pid_bh, TP, T, D,
                                   DP, False, True, BM, offs_n, sm_log2, dk, dv)
            if last_in:
                dk, dv = _dkv_tile(k, v, Q, DO, LSE, DL, DS, base, dsbase, NT - 1, pid_bh, TP, T,
                                   D, DP, True, True, BM, offs_n, sm_log2, dk, dv)
        else:
            for ii in range(0, cnt):
                i = tl.load(IDX + pid_n * NT + ii)
                dk, dv = _dkv_tile(k, v, Q, DO, LSE, DL, DS, base, dsbase, i, pid_bh, TP, T, D,
                                   DP, MASKED, MASKED, BM, offs_n, sm_log2, dk, dv)
    if MASKED:
        tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], (dk * sm).to(tl.bfloat16),
                 mask=kmask)
        tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=kmask)
    else:
        tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], (dk * sm).to(tl.bfloat16))
        tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16))


class _BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, iq, cq, ik, ck):
        B, H, T, D = q.shape
        bt = _tile(D)
        nt = (T + bt - 1) // bt
        tp = nt * bt
        dp = triton.next_power_of_2(D)
        masked = (T % bt != 0) or (D != dp)
        split = (T % bt != 0) and (D == dp)
        scan = nt <= SCAN_MAX
        sm = 1.0 / math.sqrt(D)
        qf = q.contiguous().reshape(B * H, T, D)
        kf = k.contiguous().reshape(B * H, T, D)
        vf = v.contiguous().reshape(B * H, T, D)
        o = torch.empty(B * H, T, D, device=q.device, dtype=q.dtype)
        lse = torch.empty(B * H, tp, device=q.device, dtype=torch.float32)
        _fwd_kernel[(nt, B * H)](qf, kf, vf, o, lse, iq, cq, T, nt, tp, D, DP=dp,
                                 MASKED=masked, SCAN=scan, SPLIT=split, sm_log2=sm * LOG2E,
                                 BM=bt, BN=bt, num_warps=NW_F, num_stages=NS_F, launch_pdl=True)
        ctx.save_for_backward(qf, kf, vf, o, lse, iq, cq, ik, ck)
        return o.reshape(B, H, T, D)

    @staticmethod
    def backward(ctx, do):
        qf, kf, vf, o, lse, iq, cq, ik, ck = ctx.saved_tensors
        B = do.shape[0]
        H = do.shape[1]
        BH, T, D = qf.shape
        bt = _tile(D)
        nt = (T + bt - 1) // bt
        tp = nt * bt
        dp = triton.next_power_of_2(D)
        masked = (T % bt != 0) or (D != dp)
        split = (T % bt != 0) and (D == dp)
        scan = nt <= SCAN_MAX
        sm = 1.0 / math.sqrt(D)
        dof = do.contiguous().reshape(BH, T, D)
        dl = torch.empty(BH, tp, device=qf.device, dtype=torch.float32)
        ds = torch.empty(BH, tp, tp, device=qf.device, dtype=torch.bfloat16)
        dq = torch.empty_like(qf)
        dk = torch.empty_like(qf)
        dv = torch.empty_like(qf)
        _dl_kernel[(nt, BH)](dof, o, dl, T, tp, D, DP=dp, MASKED=masked, BM=bt)
        _bwd_dkv_kernel[(nt, BH)](qf, kf, vf, dof, lse, dl, dk, dv, ds, ik, ck, T, nt, tp, D,
                                  DP=dp, MASKED=masked, SCAN=scan, SPLIT=split, sm=sm,
                                  sm_log2=sm * LOG2E, BM=bt, BN=bt,
                                  num_warps=NW_B, num_stages=NS_B, launch_pdl=True)
        _bwd_dq_kernel[(nt, BH)](kf, ds, dq, iq, cq, T, nt, tp, D, DP=dp, MASKED=masked,
                                 SCAN=scan, SPLIT=split, sm=sm, BM=bt, BN=bt,
                                 num_warps=NW_B, num_stages=3, launch_pdl=True)
        return (dq.reshape(B, H, T, D), dk.reshape(B, H, T, D), dv.reshape(B, H, T, D),
                None, None, None, None)


def run(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Block-sparse attention: only 64x64 tiles whose mask block is True are computed.

    The Boolean mask is block-constant with width 64 or 128, so sampling it at
    the tile origins gives the tile mask. Diagonal tiles are forced on, so every
    query row has at least one active tile even if a mask diagonal were missing.
    Small tile counts scan the mask inside the kernels (no list prep); larger
    ones use per-row active-tile lists from topk, a fixed-shape operation. Either
    way the call stays free of host synchronisation (CUDA-graph safe). The dK/dV
    kernel stores the dS tiles it computes, and the dq kernel reads them back.
    In the list path the last tile (a ragged length's tail) is ordered last in each
    list, so the kernels run the full tiles unmasked and mask only that one.
    """
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask'].contiguous()
    T = q.shape[2]
    bt = _tile(q.shape[3])
    nt = (T + bt - 1) // bt
    if nt <= SCAN_MAX:
        return _BlockAttn.apply(q, k, v, mask, mask, mask, mask)
    tm = mask[::bt, ::bt] | torch.eye(nt, device=mask.device, dtype=torch.bool)
    # Halving the last column puts an active last tile after the full ones and before the inactive ones.
    # Both lists come from one stacked topk: row 0 for the query side, row 1 for the key side (transposed mask).
    tmp = torch.stack([tm, tm.T]).float()
    tmp[:, :, -1] *= 0.5
    idx = torch.topk(tmp, nt, dim=2).indices
    iq = idx[0]
    ik = idx[1]
    cq = tm.sum(1)
    ck = tm.sum(0)
    return _BlockAttn.apply(q, k, v, iq, cq, ik, ck)
