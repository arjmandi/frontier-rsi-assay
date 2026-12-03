import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _map_kernel(mask_ptr, tmap_ptr, L, nc, BT: tl.constexpr):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    offs_r = pi * BT + tl.arange(0, BT)
    offs_c = pj * BT + tl.arange(0, BT)
    ok = (offs_r[:, None] < L) & (offs_c[None, :] < L)
    mb = tl.load(mask_ptr + offs_r[:, None] * L + offs_c[None, :], mask=ok, other=0)
    cnt = tl.sum(tl.sum(mb.to(tl.int32), 1), 0)
    valid = tl.minimum(L - pi * BT, BT) * tl.minimum(L - pj * BT, BT)
    cls = tl.where(cnt == 0, 0, tl.where((cnt == valid) & (valid == BT * BT), 1, 2))
    tl.store(tmap_ptr + pi * nc + pj, cls.to(tl.int8))


@triton.jit
def _fwd_kernel(q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr, mask_ptr, tmap_ptr, L, nc, qk_scale,
                D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                MASKED: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    dok = offs_d < D
    row_ok = offs_m < L
    base = pid_bh * L * D
    if MASKED:
        q = tl.load(q_ptr + base + offs_m[:, None] * D + offs_d[None, :],
                    mask=row_ok[:, None] & dok[None, :], other=0.0)
    else:
        q = tl.load(q_ptr + base + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.zeros([BM], dtype=tl.float32) - 1.0e30
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, DP], dtype=tl.float32)
    t_cur = tl.load(tmap_ptr + pid_m * nc)
    for j in range(0, nc):
        t_nx = tl.load(tmap_ptr + pid_m * nc + j + 1, mask=j + 1 < nc, other=0)
        if t_cur != 0:
            offs_n = j * BN + tl.arange(0, BN)
            col_ok = offs_n < L
            if MASKED:
                kk = tl.load(k_ptr + base + offs_n[:, None] * D + offs_d[None, :],
                             mask=col_ok[:, None] & dok[None, :], other=0.0)
                vv = tl.load(v_ptr + base + offs_n[:, None] * D + offs_d[None, :],
                             mask=col_ok[:, None] & dok[None, :], other=0.0)
            else:
                kk = tl.load(k_ptr + base + offs_n[:, None] * D + offs_d[None, :])
                vv = tl.load(v_ptr + base + offs_n[:, None] * D + offs_d[None, :])
            if t_cur == 1:
                s = tl.dot(q, tl.trans(kk)) * qk_scale
                m_new = tl.maximum(m_i, tl.max(s, 1))
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(s - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vv)
                m_i = m_new
            else:
                mb = tl.load(mask_ptr + offs_m[:, None] * L + offs_n[None, :],
                             mask=row_ok[:, None] & col_ok[None, :], other=0)
                s = tl.dot(q, tl.trans(kk)) * qk_scale
                s = tl.where(mb, s, -1.0e30)
                m_new = tl.maximum(m_i, tl.max(s, 1))
                alpha = tl.exp2(m_i - m_new)
                p = tl.where(mb, tl.exp2(s - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vv)
                m_i = m_new
        t_cur = t_nx
    out = acc / l_i[:, None]
    if MASKED:
        tl.store(o_ptr + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16),
                 mask=row_ok[:, None] & dok[None, :])
    else:
        tl.store(o_ptr + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16))
    tl.store(lse_ptr + pid_bh * L + offs_m, m_i + tl.log2(l_i), mask=row_ok)


@triton.jit
def _delta_kernel(do_ptr, o_ptr, dlt_ptr, L, D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    row_ok = offs_m < L
    base = pid_bh * L * D
    msk = row_ok[:, None] & (offs_d[None, :] < D)
    dd = tl.load(do_ptr + base + offs_m[:, None] * D + offs_d[None, :], mask=msk, other=0.0)
    oo = tl.load(o_ptr + base + offs_m[:, None] * D + offs_d[None, :], mask=msk, other=0.0)
    dlt = tl.sum(dd.to(tl.float32) * oo.to(tl.float32), 1)
    tl.store(dlt_ptr + pid_bh * L + offs_m, dlt, mask=row_ok)


@triton.jit
def _bwd_dkdv_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, dlt_ptr, dk_ptr, dv_ptr, ds_ptr,
                     mask_ptr, tmap_ptr, L, nc, qk_scale, sm_scale,
                     D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                     MASKED: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DP)
    dok = offs_d < D
    col_ok = offs_n < L
    base = pid_bh * L * D
    if MASKED:
        kk = tl.load(k_ptr + base + offs_n[:, None] * D + offs_d[None, :],
                     mask=col_ok[:, None] & dok[None, :], other=0.0)
        vv = tl.load(v_ptr + base + offs_n[:, None] * D + offs_d[None, :],
                     mask=col_ok[:, None] & dok[None, :], other=0.0)
    else:
        kk = tl.load(k_ptr + base + offs_n[:, None] * D + offs_d[None, :])
        vv = tl.load(v_ptr + base + offs_n[:, None] * D + offs_d[None, :])
    dk = tl.zeros([BN, DP], dtype=tl.float32)
    dv = tl.zeros([BN, DP], dtype=tl.float32)
    t_cur = tl.load(tmap_ptr + pid_n)
    for i in range(0, nc):
        t_nx = tl.load(tmap_ptr + (i + 1) * nc + pid_n, mask=i + 1 < nc, other=0)
        if t_cur != 0:
            offs_m = i * BM + tl.arange(0, BM)
            row_ok = offs_m < L
            # transposed orientation: rows are keys, columns are queries; no tl.trans on the tile
            # block pointers over the transposed view (head dim x query): boundary-checked, zero padded
            qT_p = tl.make_block_ptr(q_ptr + base, (D, L), (1, D), (0, i * BM), (DP, BM), (0, 1))
            dOT_p = tl.make_block_ptr(do_ptr + base, (D, L), (1, D), (0, i * BM), (DP, BM), (0, 1))
            qT = tl.load(qT_p, boundary_check=(0, 1), padding_option="zero")
            dOT = tl.load(dOT_p, boundary_check=(0, 1), padding_option="zero")
            qq = tl.trans(qT)
            dd = tl.trans(dOT)
            lse = tl.load(lse_ptr + pid_bh * L + offs_m, mask=row_ok, other=0.0)
            dlt = tl.load(dlt_ptr + pid_bh * L + offs_m, mask=row_ok, other=0.0)
            sT = tl.dot(kk, qT) * qk_scale
            if t_cur == 1:
                pT = tl.exp2(sT - lse[None, :])
            else:
                mbT = tl.load(mask_ptr + offs_m[None, :] * L + offs_n[:, None],
                              mask=row_ok[None, :] & col_ok[:, None], other=0)
                pT = tl.where(mbT, tl.exp2(sT - lse[None, :]), 0.0)
            dv += tl.dot(pT.to(tl.bfloat16), dd)
            dpT = tl.dot(vv, dOT)
            dsT = (pT * (dpT - dlt[None, :]) * sm_scale).to(tl.bfloat16)
            dk += tl.dot(dsT, qq)
            # keep this 64x64 tile of dS (stored key-major: element (key, query)) for the dq kernel
            tile = ((pid_bh * nc + i) * nc + pid_n).to(tl.int64) * (BM * BN)
            tl.store(ds_ptr + tile + tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :], dsT)
        t_cur = t_nx
    if MASKED:
        tl.store(dk_ptr + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16),
                 mask=col_ok[:, None] & dok[None, :])
        tl.store(dv_ptr + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16),
                 mask=col_ok[:, None] & dok[None, :])
    else:
        tl.store(dk_ptr + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16))
        tl.store(dv_ptr + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16))


@triton.jit
def _bwd_dq_kernel(k_ptr, ds_ptr, tmap_ptr, dq_ptr, L, nc,
                   D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   MASKED: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    dok = offs_d < D
    row_ok = offs_m < L
    base = pid_bh * L * D
    dq = tl.zeros([BM, DP], dtype=tl.float32)
    t_cur = tl.load(tmap_ptr + pid_m * nc)
    for j in range(0, nc):
        t_nx = tl.load(tmap_ptr + pid_m * nc + j + 1, mask=j + 1 < nc, other=0)
        if t_cur != 0:
            offs_n = j * BN + tl.arange(0, BN)
            col_ok = offs_n < L
            if MASKED:
                kk = tl.load(k_ptr + base + offs_n[:, None] * D + offs_d[None, :],
                             mask=col_ok[:, None] & dok[None, :], other=0.0)
            else:
                kk = tl.load(k_ptr + base + offs_n[:, None] * D + offs_d[None, :])
            tile = ((pid_bh * nc + pid_m) * nc + j).to(tl.int64) * (BM * BN)
            ds = tl.load(ds_ptr + tile + tl.arange(0, BM)[:, None] + tl.arange(0, BN)[None, :] * BM)
            dq += tl.dot(ds, kk)
        t_cur = t_nx
    if MASKED:
        tl.store(dq_ptr + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16),
                 mask=row_ok[:, None] & dok[None, :])
    else:
        tl.store(dq_ptr + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16))


def _pad_dim(D):
    # Triton needs a power-of-two block along the head dimension; the tail is masked off in the loads.
    DP = 16
    if D > 16:
        DP = 32
    if D > 32:
        DP = 64
    if D > 64:
        DP = 128
    if D > 128:
        DP = 256
    return DP


class _BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, tmap):
        B = q.shape[0]
        H = q.shape[1]
        L = q.shape[2]
        D = q.shape[3]
        DP = _pad_dim(D)
        MASKED = (L % 64 != 0) or (DP != D)
        BH = B * H
        nc = (L + 63) // 64
        sm = D ** -0.5
        o = torch.empty_like(q)
        lse = torch.empty(BH, L, dtype=torch.float32, device=q.device)
        _fwd_kernel[(nc, BH)](q, k, v, o, lse, mask, tmap, L, nc, sm * 1.4426950408889634,
                              D=D, DP=DP, BM=64, BN=64, MASKED=MASKED)
        ctx.save_for_backward(q, k, v, o, lse, mask, tmap)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, mask, tmap = ctx.saved_tensors
        B = q.shape[0]
        H = q.shape[1]
        L = q.shape[2]
        D = q.shape[3]
        DP = _pad_dim(D)
        MASKED = (L % 64 != 0) or (DP != D)
        BH = B * H
        nc = (L + 63) // 64
        sm = D ** -0.5
        do = do.contiguous()
        delta = torch.empty(BH, L, dtype=torch.float32, device=q.device)
        ds_buf = torch.empty(BH, nc, nc, 64, 64, dtype=torch.bfloat16, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        _delta_kernel[(nc, BH)](do, o, delta, L, D=D, DP=DP, BM=64)
        _bwd_dkdv_kernel[(nc, BH)](q, k, v, do, lse, delta, dk, dv, ds_buf, mask, tmap, L, nc,
                                   sm * 1.4426950408889634, sm, D=D, DP=DP, BM=64, BN=64,
                                   MASKED=MASKED)
        _bwd_dq_kernel[(nc, BH)](k, ds_buf, tmap, dq, L, nc, D=D, DP=DP, BM=64, BN=64,
                                 MASKED=MASKED)
        return dq, dk, dv, None, None


def _attn(q, k, v, mask):
    L = q.shape[2]
    nc = (L + 63) // 64
    tmap = torch.empty(nc, nc, dtype=torch.int8, device=q.device)
    _map_kernel[(nc, nc)](mask, tmap, L, nc, BT=64)
    return _BlockAttn.apply(q, k, v, mask, tmap)


def run(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    q = inputs['q'].contiguous()
    k = inputs['k'].contiguous()
    v = inputs['v'].contiguous()
    mask = inputs['mask'].contiguous()
    D = q.shape[3]
    if D > 256:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return _attn(q, k, v, mask)
