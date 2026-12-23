"""Chunked key-side moments for a fixed corrected query projection."""
from __future__ import annotations

import torch
from dataclasses import dataclass

from src.attention.rope import rope_apply, rope_apply_T


@torch.no_grad()
def k_group_statistics(x, cos, sin, geom, Wq, bq, Wk, bk, Wq_hat, Wk_hat,
                       tq, moments=False, query_chunk=8):
    """Single-sequence convenience API using the same batched implementation."""
    cache = KPassCache.build(lambda _: x, [tq], [tq] if moments else None,
                            cos=cos, sin=sin, geom=geom, Wq=Wq, bq=bq, Wk=Wk, bk=bk,
                            Wq_hat=Wq_hat, Wk_hat=Wk_hat, device=x.device,
                            dtype=x.dtype, query_chunk=query_chunk)
    g, h = cache.gradient_hessian(True) if moments else (None, None)
    return cache.objective(), g, h


def k_statistics(*args, **kwargs):
    """Scalar objective and key gradient/diagonal, summed over query heads."""
    j, g, h = k_group_statistics(*args, **kwargs)
    return j.sum(), g, h


@dataclass
class _KBlock:
    x: torch.Tensor
    q: torch.Tensor
    p: torch.Tensor
    r: torch.Tensor
    positions: torch.Tensor
    subset: torch.Tensor | None
    mask: torch.Tensor

    def to(self, device):
        return _KBlock(*(v.to(device) if v is not None else None
                         for v in (self.x, self.q, self.p, self.r, self.positions, self.subset, self.mask)))


class KPassCache:
    """Fixed teacher and corrected queries, with mutable centred logit residuals.

    Blocks are batched over sequences and grouped query heads. The cache may
    reside on CPU when the available CUDA memory cannot hold it.
    """

    def __init__(self, blocks, cos, sin, geom, device, query_chunk):
        self.blocks = blocks
        self.cos, self.sin, self.geom = cos, sin, geom
        self.device, self.query_chunk = torch.device(device), query_chunk

    @classmethod
    @torch.no_grad()
    def build(cls, x_fn, positions, moment_positions, *, cos, sin, geom, Wq, bq,
              Wk, bk, Wq_hat, Wk_hat, device, dtype, query_chunk=8):
        device = torch.device(device)
        if not positions or query_chunk < 1 or geom.n_heads % geom.n_kv_heads:
            raise ValueError("invalid K cache configuration")
        cos, sin = cos.to(device, dtype), sin.to(device, dtype)
        nk, m, h = geom.n_kv_heads, geom.group, geom.head_dim
        sample = x_fn(0)
        T, d = sample.shape
        item = torch.empty((), dtype=dtype).element_size()
        # Two attention-sized tensors plus activations and rotated queries.
        per_seq = max(1, item * (2 * geom.n_heads * max(len(t) for t in positions) * T
                                  + T * d + geom.n_heads * max(len(t) for t in positions) * h))
        free = 0
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
        # Keep as many blocks as fit while reserving space for temporary GEMMs.
        cache_budget = int(free * 0.60) if device.type == "cuda" else None
        cached_bytes = 0
        # Bound temporary batched attention allocations while retaining all samples.
        work = min(1024**3, int(free * 0.15)) if free else 1024**3
        batch_size = max(1, min(8, work // per_seq))
        blocks = []
        pending = []

        def flush():
            nonlocal cached_bytes
            if not pending:
                return
            x = torch.stack([v[0] for v in pending]).to(device, dtype)
            tq = torch.stack([v[1] for v in pending]).to(device)
            B, T, _ = x.shape
            xq = x.gather(1, tq[..., None].expand(-1, -1, d))
            def project(z, w, b, heads):
                out = z @ w.T
                if b is not None:
                    out = out + b
                return out.reshape(B, z.shape[1], heads, h)
            cq, sq = cos[tq], sin[tq]
            q = rope_apply(project(xq, Wq, bq, geom.n_heads), cq[:, :, None], sq[:, :, None])
            qh = rope_apply(project(xq, Wq_hat, bq, geom.n_heads), cq[:, :, None], sq[:, :, None])
            def group_q(a):
                return a.reshape(B, -1, nk, m, h).permute(0, 2, 3, 1, 4).contiguous()
            q, qh = group_q(q), group_q(qh)
            k = rope_apply(project(x, Wk, bk, nk), cos[None, :T, None], sin[None, :T, None])
            kh = rope_apply(project(x, Wk_hat, bk, nk), cos[None, :T, None], sin[None, :T, None])
            def logits(a, keys):
                return (a.flatten(2, 3) @ keys.permute(0, 2, 3, 1)).reshape(B, nk, m, tq.shape[1], T) * geom.scaling
            mask = torch.arange(T, device=device)[None, None, None, None, :] > tq[:, None, None, :, None]
            teacher = logits(q, k).masked_fill(mask, -torch.inf)
            p = teacher.softmax(-1)
            eps = (logits(qh, kh) - teacher.masked_fill(mask, 0)).masked_fill(mask, 0)
            r = (eps - (p * eps).sum(-1, keepdim=True)).masked_fill(mask, 0)
            sub = None
            if moment_positions is not None:
                sub = torch.stack([torch.searchsorted(v[1].contiguous(), v[2].contiguous()) for v in pending]).to(device)
            block = _KBlock(x, qh, p, r, tq, sub, mask)
            size = sum(v.numel() * v.element_size() for v in
                       (x, qh, p, r, tq, sub, mask) if v is not None)
            if cache_budget is not None and cached_bytes + size > cache_budget:
                block = block.to("cpu")
            else:
                cached_bytes += size
            blocks.append(block)
            pending.clear()

        for i, tq in enumerate(positions):
            x = sample if i == 0 else x_fn(i)
            sub = None if moment_positions is None else moment_positions[i]
            if pending and (x.shape != pending[0][0].shape or len(tq) != len(pending[0][1])
                            or (sub is not None and len(sub) != len(pending[0][2]))):
                flush()
            pending.append((x, tq, sub))
            if len(pending) >= batch_size:
                flush()
        flush()
        return cls(blocks, cos, sin, geom, device, query_chunk)

    def _count(self):
        return sum(b.positions.numel() for b in self.blocks)

    def _shift(self, b, rows, cols, values, active):
        B, T, _ = b.x.shape
        nk, h, s = self.geom.n_kv_heads, self.geom.head_dim, self.geom.scaling
        if active is not None:
            rows = torch.searchsorted(active, rows // h) * h + rows % h
            nk = active.numel()
        # Gather only flipped input columns, scatter into unrotated key rows.
        dk = b.x.new_zeros(B, T, nk * h)
        selected = b.x.index_select(-1, cols) * values
        dk.scatter_add_(2, rows[None, None, :].expand(B, T, -1), selected)
        dk = rope_apply(dk.reshape(B, T, nk, h), self.cos[None, :T, None], self.sin[None, :T, None])
        q = b.q if active is None else b.q.index_select(1, active)
        p = b.p if active is None else b.p.index_select(1, active)
        ds = (q.flatten(2, 3) @ dk.permute(0, 2, 3, 1)).reshape_as(p) * s
        ds = ds - (p * ds).sum(-1, keepdim=True)
        return ds.masked_fill(b.mask, 0)

    @torch.no_grad()
    def objective(self):
        total = None
        for stored in self.blocks:
            b = stored.to(self.device)
            v = (0.5 * b.p * b.r.square()).sum(dim=(0, 2, 3, 4))
            total = v if total is None else total + v
        return total / self._count()

    @torch.no_grad()
    def objective_with_dense_delta(self, delta):
        """Measure dtype rounding at write-back without rebuilding the teacher."""
        total = None
        nk, h, s = self.geom.n_kv_heads, self.geom.head_dim, self.geom.scaling
        for stored in self.blocks:
            b = stored.to(self.device)
            B, T, _ = b.x.shape
            dk = (b.x @ delta.T).reshape(B, T, nk, h)
            dk = rope_apply(dk, self.cos[None, :T, None], self.sin[None, :T, None])
            ds = (b.q.flatten(2, 3) @ dk.permute(0, 2, 3, 1)).reshape_as(b.p) * s
            ds -= (b.p * ds).sum(-1, keepdim=True)
            v = (0.5 * b.p * (b.r + ds).square()).sum(dim=(0, 2, 3, 4))
            total = v if total is None else total + v
        return total / self._count()

    @torch.no_grad()
    def delta(self, rows, cols, values, active=None):
        total = None
        for stored in self.blocks:
            b = stored.to(self.device)
            ds = self._shift(b, rows, cols, values, active)
            p = b.p if active is None else b.p.index_select(1, active)
            r = b.r if active is None else b.r.index_select(1, active)
            v = (p * ds * (r + 0.5 * ds)).sum(dim=(0, 2, 3, 4))
            total = v if total is None else total + v
        total = total / self._count()
        if active is not None:
            full = total.new_zeros(self.geom.n_kv_heads)
            return full.index_copy_(0, active, total)
        return total

    @torch.no_grad()
    def apply(self, rows, cols, values, accepted, active=None):
        values = values * accepted[rows // self.geom.head_dim].to(values.dtype)
        for stored in self.blocks:
            b = stored.to(self.device)
            ds = self._shift(b, rows, cols, values, active)
            if active is None:
                b.r.add_(ds)
                if b.r.device != stored.r.device:
                    stored.r.copy_(b.r)
            else:
                updated = b.r.index_select(1, active) + ds
                stored.r.index_copy_(1, active.to(stored.r.device), updated.to(stored.r.device))

    @torch.no_grad()
    def gradient_hessian(self, hessian=False):
        nk, h, s = self.geom.n_kv_heads, self.geom.head_dim, self.geom.scaling
        grad = diag = None
        count = 0
        for stored in self.blocks:
            b = stored.to(self.device)
            if b.subset is None:
                raise ValueError("moment positions required")
            B, _, m, _, T = b.p.shape
            idx = b.subset[:, None, None, :, None]
            p = b.p.gather(3, idx.expand(B, nk, m, -1, T))
            r = b.r.gather(3, idx.expand_as(p))
            q = b.q.gather(3, idx.expand(B, nk, m, -1, h))
            count += B * p.shape[3]
            # Sum over queries before multiplying by input activations.
            qr = q.flatten(2, 3)
            weighted = (p * r).flatten(2, 3).transpose(-1, -2) @ qr
            zsum = rope_apply_T(weighted, self.cos[None, None, :T], self.sin[None, None, :T])
            g = (zsum.transpose(-1, -2) @ b.x[:, None]).sum(0) * s
            grad = g if grad is None else grad + g
            if hessian:
                d = b.x.shape[-1]
                # Bound temporary [B, group, head, query, key, dim] and [query, dim, input].
                limit = max(1, (128 * 1024**2) // (b.x.element_size() * B * nk * m * h * (T + d)))
                chunk = min(self.query_chunk, limit)
                for start in range(0, p.shape[3], chunk):
                    pc, qc = p[:, :, :, start:start+chunk], q[:, :, :, start:start+chunk]
                    z = rope_apply_T(qc[..., None, :], self.cos[None, None, None, None, :T],
                                     self.sin[None, None, None, None, :T])
                    first = (pc[..., None] * z).transpose(-1, -2) @ b.x[:, None, None, None]
                    second = (pc[..., None] * z.square()).sum(dim=(2, 3)).transpose(-1, -2) @ b.x.square()[:, None]
                    hh = (second.sum(0) - first.square().sum(dim=(0, 2, 3))) * (s * s)
                    diag = hh if diag is None else diag + hh
        d = grad.shape[-1]
        return grad.reshape(nk * h, d) / count, (None if diag is None else
            diag.clamp_min(0).reshape(nk * h, d) / count)
