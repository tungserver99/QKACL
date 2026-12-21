"""Chunked key-side moments for a fixed corrected query projection."""
from __future__ import annotations

import torch

from src.attention.geometry import project_heads
from src.attention.rope import rope_apply, rope_apply_T


@torch.no_grad()
def k_group_statistics(x, cos, sin, geom, Wq, bq, Wk, bk, Wq_hat, Wk_hat,
                       tq, moments=False, query_chunk=8):
    """Return J per KV group and optionally G/H. Average over queries, sum heads.

    Each query is centred under its own causal teacher distribution. The key at
    position zero remains in the key domain. Temporary attention is one head
    and at most query_chunk rows at a time.
    """
    if tq.numel() == 0 or query_chunk < 1 or geom.n_heads % geom.n_kv_heads:
        raise ValueError("invalid query sample, chunk size or GQA geometry")
    T, d = x.shape
    h, nkv, s = geom.head_dim, geom.n_kv_heads, geom.scaling
    q = rope_apply(project_heads(x[tq], Wq, bq, geom.n_heads, h),
                   cos[tq, None], sin[tq, None])
    qh = rope_apply(project_heads(x[tq], Wq_hat, bq, geom.n_heads, h),
                    cos[tq, None], sin[tq, None])
    k = rope_apply(project_heads(x, Wk, bk, nkv, h), cos[:T, None], sin[:T, None])
    kh = rope_apply(project_heads(x, Wk_hat, bk, nkv, h), cos[:T, None], sin[:T, None])
    J = x.new_zeros(nkv)
    G = x.new_zeros(nkv, h, d) if moments else None
    H = x.new_zeros(nkv, h, d) if moments else None
    positions = torch.arange(T, device=x.device)
    for j in range(geom.n_heads):
        g = j // geom.group
        for start in range(0, tq.numel(), query_chunk):
            sl = slice(start, start + query_chunk)
            mask = positions[None] > tq[sl, None]
            teacher = s * (q[sl, j] @ k[:, g].T)
            p = teacher.masked_fill(mask, -torch.inf).softmax(-1)
            eps = (s * (qh[sl, j] @ kh[:, g].T) - teacher).masked_fill(mask, 0)
            centered = eps - (p * eps).sum(-1, keepdim=True)
            J[g] += 0.5 * (p * centered.square()).sum()
            if moments:
                # Z_ts = P_s^T u_t. A[o,i] = scaling * Z_ts[o] * x_s[i].
                z = rope_apply_T(qh[sl, j, None, :], cos[None, :T], sin[None, :T])
                G[g] += s * ((p.mul(centered)[..., None] * z).sum(0).T @ x)
                first = (p[..., None] * z).transpose(1, 2) @ x
                second = ((p[..., None] * z.square()).sum(0).T @ x.square())
                H[g] += s * s * (second - first.square().sum(0))
    n = tq.numel()
    return J / n, None if G is None else G.reshape(nkv * h, d) / n, (
        None if H is None else H.clamp_min(0).reshape(nkv * h, d) / n)


def k_statistics(*args, **kwargs):
    """Scalar objective and key gradient/diagonal, summed over query heads."""
    j, g, h = k_group_statistics(*args, **kwargs)
    return j.sum(), g, h
