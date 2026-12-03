# Candidate 6: block-sparse masked attention (Triton), 64-row tiles, software-pipelined tile loops.
#
# Promises the statement / input maker give (used here):
#   - q, k, v: BF16 CUDA [batch, heads, T, D]; 256 <= T <= 8192.
#   - mask: bool [T, T], identical for every batch and head; block width BS in {64,128},
#     aligned at 0 and cropped at T. BS is a multiple of 64, so every aligned 64x64 tile is
#     uniform: tile (i, j) is active iff mask[64*i, 64*j].
#   - diagonal blocks always present: every query tile has at least one active key tile.
# Design: each program reads its row (or column) of tile activity once into registers. The
# loop walks the active tiles only; the next active tile's K/V (or Q/dO) is loaded before the
# current tile is computed, so load latency overlaps compute. No index arrays, no host sync.
# Size debts: LSE and DELTA buffers [B*H, NT*64] fp32; NT = ceil(T/64).
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(Q, K, V, O, LSE, MASK, T, NTP, NT, scale, D: tl.constexpr, BD: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * 64 + tl.arange(0, 64)
    offs_d = tl.arange(0, BD)
    m_ok = offs_m < T
    d_ok = offs_d < D
    md = m_ok[:, None] & d_ok[None, :]
    base = bh * T * D
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=md, other=0.0)
    ar = tl.arange(0, 128)
    row = tl.load(MASK + pid_m * 64 * T + ar * 64, mask=ar < NT, other=0).to(tl.int32)
    nact = tl.sum(row, 0)
    cur = tl.min(tl.where(row > 0, ar, NT), 0)
    offs_c = cur * 64 + tl.arange(0, 64)
    kc = tl.load(K + base + offs_c[:, None] * D + offs_d[None, :], mask=(offs_c[:, None] < T) & d_ok[None, :], other=0.0)
    vc = tl.load(V + base + offs_c[:, None] * D + offs_d[None, :], mask=(offs_c[:, None] < T) & d_ok[None, :], other=0.0)
    m_i = tl.full((64,), -1e30, tl.float32)
    l_i = tl.zeros((64,), tl.float32)
    acc = tl.zeros((64, BD), tl.float32)
    for it in range(nact):
        nxt = tl.min(tl.where((row > 0) & (ar > cur), ar, NT), 0)
        offs_n = nxt * 64 + tl.arange(0, 64)
        nn = (offs_n[:, None] < T) & (nxt < NT) & d_ok[None, :]
        kn = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nn, other=0.0)
        vn = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nn, other=0.0)
        s = tl.dot(q, tl.trans(kc)) * (scale * 1.4426950408889634)
        s = tl.where((cur * 64 + tl.arange(0, 64))[None, :] < T, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vc)
        m_i = m_new
        cur = nxt
        kc = kn
        vc = vn
    out = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16), mask=md)
    tl.store(LSE + (bh * NTP + offs_m) * 2, m_i + tl.log2(l_i), mask=m_ok)


@triton.jit
def _delta(O, DO, DELTA, T, NTP, D: tl.constexpr, BD: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * 64 + tl.arange(0, 64)
    offs_d = tl.arange(0, BD)
    m_ok = offs_m < T
    d_ok = offs_d < D
    md = m_ok[:, None] & d_ok[None, :]
    base = bh * T * D
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=md, other=0.0).to(tl.float32)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=md, other=0.0).to(tl.float32)
    tl.store(DELTA + (bh * NTP + offs_m) * 2 + 1, tl.sum(o * do, 1), mask=m_ok)
@triton.jit
def _bwd_dq(DS, K, DQ, MASK, T, NT, scale, D: tl.constexpr, BD: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = pid_m * 64 + tl.arange(0, 64)
    offs_d = tl.arange(0, BD)
    m_ok = offs_m < T
    d_ok = offs_d < D
    md = m_ok[:, None] & d_ok[None, :]
    base = bh * T * D
    ar = tl.arange(0, 128)
    row = tl.load(MASK + pid_m * 64 * T + ar * 64, mask=ar < NT, other=0).to(tl.int32)
    nact = tl.sum(row, 0)
    cur = tl.max(tl.where(row > 0, ar, -1), 0)
    offs_c = cur * 64 + tl.arange(0, 64)
    kc = tl.load(K + base + offs_c[:, None] * D + offs_d[None, :], mask=(offs_c[:, None] < T) & d_ok[None, :], other=0.0)
    rr = tl.arange(0, 64)
    cc = tl.arange(0, 64)
    dq = tl.zeros((64, BD), tl.float32)
    for it in range(nact):
        nxt = tl.max(tl.where((row > 0) & (ar < cur), ar, -1), 0)
        offs_n = nxt * 64 + tl.arange(0, 64)
        nn = (offs_n[:, None] < T) & (nxt >= 0) & d_ok[None, :]
        kn = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nn, other=0.0)
        dst = tl.load(DS + ((bh * NT + pid_m) * NT + cur).to(tl.int64) * 4096 + rr[:, None] * 64 + cc[None, :])
        dq += tl.dot(dst, kc)
        cur = nxt
        kc = kn
    dq = dq * scale
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(tl.bfloat16), mask=md)


@triton.jit
def _bwd_dkv(Q, K, V, DO, LSE, DELTA, DK, DV, DS, MASK, T, NTP, NT, scale, D: tl.constexpr, BD: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    offs_n = pid_n * 64 + tl.arange(0, 64)
    offs_d = tl.arange(0, BD)
    n_ok = offs_n < T
    d_ok = offs_d < D
    nd = n_ok[:, None] & d_ok[None, :]
    base = bh * T * D
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=nd, other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=nd, other=0.0)
    ar = tl.arange(0, 128)
    col = tl.load(MASK + ar * 64 * T + pid_n * 64, mask=ar < NT, other=0).to(tl.int32)
    nact = tl.sum(col, 0)
    cur = tl.min(tl.where(col > 0, ar, NT), 0)
    dk = tl.zeros((64, BD), tl.float32)
    dv = tl.zeros((64, BD), tl.float32)
    for it in range(nact):
        offs_c = cur * 64 + tl.arange(0, 64)
        mc = (offs_c < T)
        mdc = mc[:, None] & d_ok[None, :]
        qc = tl.load(Q + base + offs_c[:, None] * D + offs_d[None, :], mask=mdc, other=0.0)
        doc = tl.load(DO + base + offs_c[:, None] * D + offs_d[None, :], mask=mdc, other=0.0)
        lsec = tl.load(LSE + (bh * NTP + offs_c) * 2, mask=mc, other=0.0)
        deltac = tl.load(DELTA + (bh * NTP + offs_c) * 2 + 1, mask=mc, other=0.0)
        s = tl.dot(qc, tl.trans(k)) * (scale * 1.4426950408889634)
        s = tl.where(n_ok[None, :], s, -1e30)
        p = tl.exp2(s - lsec[:, None])
        dp = tl.dot(doc, tl.trans(v))
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), doc)
        ds = p * (dp - deltac[:, None])
        tl.store(DS + ((bh * NT + cur) * NT + pid_n).to(tl.int64) * 4096 + tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :], ds.to(tl.bfloat16))
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), qc)
        cur = tl.min(tl.where((col > 0) & (ar > cur), ar, NT), 0)
    dk = dk * scale
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], dk.to(tl.bfloat16), mask=nd)
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(tl.bfloat16), mask=nd)


class _BlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        B = q.shape[0]
        H = q.shape[1]
        T = q.shape[2]
        D = q.shape[3]
        NT = (T + 63) // 64
        NTP = NT * 64
        bh = B * H
        BD = triton.next_power_of_2(D)
        scale = 1.0 / (D ** 0.5)
        o = torch.empty_like(q)
        lse = torch.empty((bh, NTP, 2), dtype=torch.float32, device=q.device)
        _fwd[(NT, bh)](q, k, v, o, lse, mask, T, NTP, NT, scale, D=D, BD=BD, num_stages=1, num_warps=4)
        ctx.save_for_backward(q, k, v, o, lse, mask)
        return o

    @staticmethod
    def backward(ctx, grad_o):
        q, k, v, o, lse, mask = ctx.saved_tensors
        B = q.shape[0]
        H = q.shape[1]
        T = q.shape[2]
        D = q.shape[3]
        NT = (T + 63) // 64
        NTP = NT * 64
        bh = B * H
        BD = triton.next_power_of_2(D)
        scale = 1.0 / (D ** 0.5)
        do = grad_o.contiguous()
        delta = torch.empty((bh, T), dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        _delta[(NT, bh)](o, do, lse, T, NTP, D=D, BD=BD, num_stages=1, num_warps=4)
        ds_buf = torch.empty((bh, NT, NT, 64, 64), dtype=torch.bfloat16, device=q.device)
        _bwd_dkv[(NT, bh)](q, k, v, do, lse, lse, dk, dv, ds_buf, mask, T, NTP, NT, scale, D=D, BD=BD, num_stages=1, num_warps=4)
        _bwd_dq[(NT, bh)](ds_buf, k, dq, mask, T, NT, scale, D=D, BD=BD, num_stages=3, num_warps=4)
        return dq, dk, dv, None


def run(inputs):
    q = inputs['q'].contiguous()
    k = inputs['k'].contiguous()
    v = inputs['v'].contiguous()
    mask = inputs['mask'].contiguous()
    return _BlockAttn.apply(q, k, v, mask)
