import math
import torch
import triton
import triton.language as tl

# Block-sparse flash attention (forward + backward) in Triton, 64x64 tiles.
# Tiles are sorted per row: fully allowed tiles first (no element mask needed),
# then partially allowed tiles (element mask read per tile). Empty tiles are skipped.
BM = 64
BN = 64
LOG2E = 1.4426950408889634


@triton.jit
def _fwd_kernel(q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr, mask_ptr, kvidx_ptr, kvcnt_ptr,
                T, nN, scale_log2, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    z = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), 8), D)
    row_ok = offs_m < T
    q = tl.load(q_ptr + z * T * D + offs_m[:, None] * D + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    m_i = tl.full([BM], -1e30, tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    cf = tl.load(kvcnt_ptr + pid_m * 2)
    ca = tl.load(kvcnt_ptr + pid_m * 2 + 1)
    for jj in range(0, cf):
        jn = tl.load(kvidx_ptr + pid_m * nN + jj)
        offs_kn = jn * BN + offs_n
        col_ok = offs_kn < T
        kv_off = z * T * D + offs_kn[:, None] * D + offs_d[None, :]
        k = tl.load(k_ptr + kv_off, mask=col_ok[:, None], other=0.0)
        v = tl.load(v_ptr + kv_off, mask=col_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale_log2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    for jj in range(cf, ca):
        jn = tl.load(kvidx_ptr + pid_m * nN + jj)
        offs_kn = jn * BN + offs_n
        col_ok = offs_kn < T
        kv_off = z * T * D + offs_kn[:, None] * D + offs_d[None, :]
        k = tl.load(k_ptr + kv_off, mask=col_ok[:, None], other=0.0)
        v = tl.load(v_ptr + kv_off, mask=col_ok[:, None], other=0.0)
        ok = tl.load(mask_ptr + offs_m[:, None] * T + offs_kn[None, :], mask=row_ok[:, None] & col_ok[None, :], other=False)
        s = tl.dot(q, tl.trans(k)) * scale_log2
        s = tl.where(ok, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.where(ok, tl.exp2(s - m_new[:, None]), 0.0)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(o_ptr + z * T * D + offs_m[:, None] * D + offs_d[None, :], o.to(tl.bfloat16), mask=row_ok[:, None])
    tl.store(lse_ptr + z * T + offs_m, m_i + tl.log(l_i) * 1.4426950408889634, mask=row_ok)


@triton.jit
def _dd_kernel(do_ptr, o_ptr, dd_ptr, T, BM: tl.constexpr, D: tl.constexpr):
    pid_m = tl.program_id(0)
    z = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < T
    off = z * T * D + offs_m[:, None] * D + offs_d[None, :]
    do = tl.load(do_ptr + off, mask=row_ok[:, None], other=0.0)
    o = tl.load(o_ptr + off, mask=row_ok[:, None], other=0.0)
    dd = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    tl.store(dd_ptr + z * T + offs_m, dd, mask=row_ok)


@triton.jit
def _bwd_dq_kernel(k_ptr, ds_ptr, dq_ptr, kvidx_ptr, kvcnt_ptr, T, nM, nN, scale,
                   BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    # dq for one row tile: dq = sum over its nonempty column tiles of ds_tile @ k_tile.
    # ds tiles were written by the dK/dV kernel (zero where the mask is not allowed).
    pid_m = tl.program_id(0)
    z = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_r = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < T
    dq = tl.zeros([BM, D], dtype=tl.float32)
    ca = tl.load(kvcnt_ptr + pid_m * 2 + 1)
    for jj in range(0, ca):
        jn = tl.load(kvidx_ptr + pid_m * nN + jj)
        offs_kn = jn * BN + offs_n
        col_ok = offs_kn < T
        kv_off = z * T * D + offs_kn[:, None] * D + offs_d[None, :]
        k = tl.load(k_ptr + kv_off, mask=col_ok[:, None], other=0.0)
        ds = tl.load(ds_ptr + ((z * nM + pid_m) * nN + jn) * BM * BN + offs_r[:, None] * BN + offs_n[None, :])
        dq += tl.dot(ds, k)
    q_off = z * T * D + offs_m[:, None] * D + offs_d[None, :]
    tl.store(dq_ptr + q_off, (dq * scale).to(tl.bfloat16), mask=row_ok[:, None])


@triton.jit
def _bwd_dkdv_kernel(q_ptr, k_ptr, v_ptr, do_ptr, dk_ptr, dv_ptr, lse_ptr, dd_ptr, mask_ptr, qidx_ptr, qcnt_ptr, ds_ptr,
                     T, nM, nN, scale, scale_log2, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    pid_n = tl.program_id(0)
    z = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m0 = tl.arange(0, BM)
    offs_nb = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    col_ok = offs_n < T
    kv_off = z * T * D + offs_n[:, None] * D + offs_d[None, :]
    k = tl.load(k_ptr + kv_off, mask=col_ok[:, None], other=0.0)
    v = tl.load(v_ptr + kv_off, mask=col_ok[:, None], other=0.0)
    dk = tl.zeros([BN, D], dtype=tl.float32)
    dv = tl.zeros([BN, D], dtype=tl.float32)
    cf = tl.load(qcnt_ptr + pid_n * 2)
    ca = tl.load(qcnt_ptr + pid_n * 2 + 1)
    for ii in range(0, cf):
        im = tl.load(qidx_ptr + pid_n * nM + ii)
        offs_m = im * BM + offs_m0
        row_ok = offs_m < T
        q_off = z * T * D + offs_m[:, None] * D + offs_d[None, :]
        q = tl.load(q_ptr + q_off, mask=row_ok[:, None], other=0.0)
        do = tl.load(do_ptr + q_off, mask=row_ok[:, None], other=0.0)
        lse = tl.load(lse_ptr + z * T + offs_m, mask=row_ok, other=0.0)
        dd = tl.load(dd_ptr + z * T + offs_m, mask=row_ok, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale_log2
        p = tl.exp2(s - lse[:, None])
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dd[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
        tl.store(ds_ptr + ((z * nM + im) * nN + pid_n) * BM * BN + offs_m0[:, None] * BN + offs_nb[None, :], ds.to(tl.bfloat16))
    for ii in range(cf, ca):
        im = tl.load(qidx_ptr + pid_n * nM + ii)
        offs_m = im * BM + offs_m0
        row_ok = offs_m < T
        q_off = z * T * D + offs_m[:, None] * D + offs_d[None, :]
        q = tl.load(q_ptr + q_off, mask=row_ok[:, None], other=0.0)
        do = tl.load(do_ptr + q_off, mask=row_ok[:, None], other=0.0)
        lse = tl.load(lse_ptr + z * T + offs_m, mask=row_ok, other=0.0)
        dd = tl.load(dd_ptr + z * T + offs_m, mask=row_ok, other=0.0)
        ok = tl.load(mask_ptr + offs_m[:, None] * T + offs_n[None, :], mask=row_ok[:, None] & col_ok[None, :]) & row_ok[:, None] & col_ok[None, :]
        s = tl.dot(q, tl.trans(k)) * scale_log2
        s = tl.where(ok, s, -1e30)
        p = tl.where(ok, tl.exp2(s - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - dd[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
        tl.store(ds_ptr + ((z * nM + im) * nN + pid_n) * BM * BN + offs_m0[:, None] * BN + offs_nb[None, :], ds.to(tl.bfloat16))
    tl.store(dk_ptr + kv_off, (dk * scale).to(tl.bfloat16), mask=col_ok[:, None])
    tl.store(dv_ptr + kv_off, dv.to(tl.bfloat16), mask=col_ok[:, None])




@triton.jit
def _count_kernel(mask_ptr, cnt_ptr, T, nN, BM: tl.constexpr, BN: tl.constexpr):
    # Allowed elements of one BM x BN block of the mask (out-of-range elements count as not allowed).
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    rows = pi * BM + tl.arange(0, BM)
    cols = pj * BN + tl.arange(0, BN)
    ok = (rows[:, None] < T) & (cols[None, :] < T)
    mi = tl.load(mask_ptr + rows[:, None] * T + cols[None, :], mask=ok).to(tl.int32)
    c = tl.sum(tl.sum(tl.where(ok, mi, 0), 1), 0)
    tl.store(cnt_ptr + pi * nN + pj, c)


@triton.jit
def _list_kernel(cnt_ptr, idx_ptr, lcnt_ptr, NI, nN, NB: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    # One launch for both sides: programs 0..nN-1 are row tiles, nN..2nN-1 column tiles (square tile grid).
    # One program per row tile (ROWS) or column tile. Key of partner tile: BM*BN minus its block count
    # (full 0, partial, empty BM*BN); padding after that. Partner indices are written in key order
    # (ties by index): full tiles first, most-allowed partial next, empty last.
    pid = tl.program_id(0)
    iv = tl.arange(0, NB)
    if pid < nN:
        cv = tl.load(cnt_ptr + pid * nN + iv, mask=iv < NI, other=0)
        ob = pid * NI
    else:
        cv = tl.load(cnt_ptr + iv * nN + (pid - nN), mask=iv < NI, other=0)
        ob = nN * NI + (pid - nN) * NI
    key_v = tl.where(iv < NI, BM * BN - cv, 3 * BM * BN)
    key_k = key_v[None, :]
    key_j = key_v[:, None]
    before = (key_k < key_j) | ((key_k == key_j) & (iv[None, :] < iv[:, None]))
    pos = tl.sum(before.to(tl.int32), 1)
    tl.store(idx_ptr + ob + pos, iv, mask=key_v < 3 * BM * BN)
    cf = tl.sum(tl.where(key_v == 0, 1, 0), 0)
    ct = tl.sum(tl.where(key_v < BM * BN, 1, 0), 0)
    tl.store(lcnt_ptr + pid * 2, cf)
    tl.store(lcnt_ptr + pid * 2 + 1, ct)


class _BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, kvidx, kvcnt, qidx, qcnt, scl):
        Z = q.shape[0]
        T = q.shape[1]
        D = q.shape[2]
        nN = kvidx.shape[1]
        nM = qidx.shape[1]
        sc = 1.0 / math.sqrt(scl.shape[0])
        o = torch.empty_like(q)
        lse = torch.empty([Z, T], dtype=torch.float32, device=q.device)
        ns = 2
        if D > 128:
            ns = 1
        _fwd_kernel[(nM, Z)](q, k, v, o, lse, mask, kvidx, kvcnt, T, nN, sc * LOG2E, BM=BM, BN=BN, D=D, num_stages=ns)
        ctx.save_for_backward(q, k, v, o, lse, mask, kvidx, kvcnt, qidx, qcnt, scl)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, mask, kvidx, kvcnt, qidx, qcnt, scl = ctx.saved_tensors
        Z = q.shape[0]
        T = q.shape[1]
        D = q.shape[2]
        nN = kvidx.shape[1]
        nM = qidx.shape[1]
        sc = 1.0 / math.sqrt(scl.shape[0])
        do = do.contiguous()
        dd = torch.empty([Z, T], dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dsb = torch.empty([Z, nM, nN, BM, BN], dtype=torch.bfloat16, device=q.device)
        ns = 2
        if D > 128:
            ns = 1
        _dd_kernel[(nM, Z)](do, o, dd, T, BM=BM, D=D)
        _bwd_dkdv_kernel[(nN, Z)](q, k, v, do, dk, dv, lse, dd, mask, qidx, qcnt, dsb, T, nM, nN, sc, sc * LOG2E, BM=BM, BN=BN, D=D, num_stages=ns)
        _bwd_dq_kernel[(nM, Z)](k, dsb, dq, kvidx, kvcnt, T, nM, nN, sc, BM=BM, BN=BN, D=D, num_stages=ns)
        return dq, dk, dv, None, None, None, None, None, None


def run(inputs):
    q = inputs['q']
    k = inputs['k']
    v = inputs['v']
    mask = inputs['mask']
    B = q.shape[0]
    H = q.shape[1]
    T = q.shape[2]
    D = q.shape[3]
    # The true head dimension travels as the shape of a small tensor (scalars cannot be stored on ctx).
    scl = q[0, 0, 0, :D]
    # Head dimensions that are not powers of two (e.g. 96) are zero-padded to the next size.
    DP = 64
    if D > 64:
        DP = 128
    if D > 128:
        DP = 256
    if DP != D:
        qp = torch.zeros([B, H, T, DP], dtype=q.dtype, device=q.device)
        kp = torch.zeros([B, H, T, DP], dtype=q.dtype, device=q.device)
        vp = torch.zeros([B, H, T, DP], dtype=q.dtype, device=q.device)
        qp[:, :, :, :D] = q
        kp[:, :, :, :D] = k
        vp[:, :, :, :D] = v
        q = qp
        k = kp
        v = vp
    nM = (T + BM - 1) // BM
    nN = (T + BN - 1) // BN
    cnt = torch.empty([nM, nN], dtype=torch.int32, device=q.device)
    _count_kernel[(nM, nN)](mask, cnt, T, nN, BM=BM, BN=BN)
    nbk = triton.next_power_of_2(nN)
    nbq = triton.next_power_of_2(nM)
    idx_all = torch.empty([2 * nM * nN], dtype=torch.int32, device=q.device)
    cnt_all = torch.empty([nM + nN, 2], dtype=torch.int32, device=q.device)
    _list_kernel[(nM + nN,)](cnt, idx_all, cnt_all, nN, nN, NB=nbk, BM=BM, BN=BN)
    kvidx = idx_all[:nM * nN].view(nM, nN)
    qidx = idx_all[nM * nN:].view(nN, nM)
    kvcnt = cnt_all[:nM]
    qcnt = cnt_all[nM:]
    out = _BlockAttn.apply(q.reshape(B * H, T, DP).contiguous(), k.reshape(B * H, T, DP).contiguous(),
                           v.reshape(B * H, T, DP).contiguous(), mask.contiguous(),
                           kvidx, kvcnt, qidx, qcnt, scl)
    out = out.reshape(B, H, T, DP)
    if DP != D:
        out = out[:, :, :, :D]
    return out
