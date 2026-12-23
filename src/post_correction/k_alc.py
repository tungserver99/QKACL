"""Key correction with cached, exact per-KV-group batch tests."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import torch

from src.attention.k_stats import KPassCache


@dataclass
class KALCConfig:
    max_flip_percent: float = 0.05
    queries_per_seq: int = 256
    moment_queries_per_seq: int = 32
    accept_queries_per_seq: int = 32
    batch_init: int = 16
    batch_max: int = 64
    row_cap: int = 1
    refresh_every: int = 5
    max_rounds: int = 200
    patience: int = 8
    query_chunk: int = 8
    seed: int = 42


class KLatticeCorrector:
    def __init__(self, config=None):
        self.config = config or KALCConfig()
        self.last_opt_queries = []
        self.last_accept_queries = []

    def _positions(self, T, n, seed, subset=None):
        if T < 2:
            raise ValueError("K-pass needs at least two positions")
        gen = torch.Generator().manual_seed(seed)
        pos = (torch.randperm(T - 1, generator=gen)[:min(n, T - 1)] + 1).sort().values
        if subset is None:
            return pos
        idx = torch.randperm(len(pos), generator=gen)[:min(subset, len(pos))].sort().values
        return pos, pos[idx]

    @torch.no_grad()
    def correct(self, *, geom, cos, sin, opt_x, n_opt, acc_x, n_acc,
                Wq_fp, bq, Wk_fp, bk, Wq_hat, lattice, writeback_dtype=None):
        cfg = self.config
        if n_opt <= 0 or n_acc <= 0 or acc_x is None:
            raise ValueError("K-pass requires separate optimization and acceptance sequences")
        if min(cfg.queries_per_seq, cfg.moment_queries_per_seq,
               cfg.accept_queries_per_seq, cfg.row_cap, cfg.refresh_every) < 1:
            raise ValueError("K-pass sample sizes, row cap and refresh must be positive")
        start = time.perf_counter()
        W = lattice.weight()
        dev, dt = W.device, W.dtype
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        if dt not in (torch.float32, torch.float64):
            raise ValueError("K-pass lattice must be FP32 or FP64")
        groups, h, d = geom.n_kv_heads, geom.head_dim, W.shape[1]
        # Pipeline calibration sequences have equal length within each split.
        Topt, Tacc = opt_x(0).shape[0], acc_x(0).shape[0]
        pairs = [self._positions(Topt, cfg.queries_per_seq, cfg.seed * 1_000_003 + i,
                                 cfg.moment_queries_per_seq) for i in range(n_opt)]
        self.last_opt_queries = [a.to(dev) for a, _ in pairs]
        subset = [b.to(dev) for _, b in pairs]
        self.last_accept_queries = [self._positions(
            Tacc, cfg.accept_queries_per_seq, cfg.seed * 1_000_003 + 500_009 + i).to(dev)
            for i in range(n_acc)]
        common = dict(cos=cos, sin=sin, geom=geom, Wq=Wq_fp, bq=bq, Wk=Wk_fp, bk=bk,
                      Wq_hat=Wq_hat, Wk_hat=W, device=dev, dtype=dt, query_chunk=cfg.query_chunk)
        opt = KPassCache.build(opt_x, self.last_opt_queries, subset, **common)
        acc = KPassCache.build(acc_x, self.last_accept_queries, None, **common)
        del common
        opt0, acc0 = opt.objective(), acc.objective()
        rounded_before = None if writeback_dtype is None else acc.objective_with_dense_delta(
            W.to(writeback_dtype).to(dt) - W)
        G, H = opt.gradient_hessian(True)
        direction = torch.sign(lattice.pre - lattice.codes)
        direction = torch.where(direction == 0, 1, direction)
        target = lattice.codes + direction
        valid = (target >= lattice.min_int) & (target <= lattice.max_int)
        step = direction * lattice.scale_eff
        used, blocked = torch.zeros_like(valid), torch.zeros_like(valid)
        rows = torch.zeros(W.shape[0], dtype=torch.long, device=dev)
        budget = int(cfg.max_flip_percent * d)
        size = torch.full((groups,), max(1, cfg.batch_init), device=dev, dtype=torch.long)
        rejects = torch.zeros_like(size)
        done = torch.zeros(groups, device=dev, dtype=torch.bool)
        cap = min(cfg.row_cap, d)
        ranks = torch.arange(cap, device=dev)
        kr = min(max(1, cfg.batch_max), h * cap)
        batch_rank = torch.arange(kr, device=dev)[None]
        group_ids = torch.arange(groups, device=dev)
        history_tensors = []
        rounds = refreshes = 0
        for rnd in range(cfg.max_rounds if budget > 0 else 0):
            rounds = rnd + 1
            if rnd and rnd % cfg.refresh_every == 0:
                G, _ = opt.gradient_hessian(False)
                refreshes += 1
            score = step * G + 0.5 * step.square() * H
            available = valid & ~used & ~blocked & (rows[:, None] < budget)
            score = score.masked_fill(~available | (score >= 0), torch.inf)
            vals, cols = score.topk(cap, dim=1, largest=False)
            vals = vals.masked_fill(ranks[None] >= (budget - rows)[:, None], torch.inf)
            vals, idx = vals.reshape(groups, h * cap).topk(kr, dim=1, largest=False)
            sel = torch.isfinite(vals) & (batch_rank < size[:, None]) & ~done[:, None]
            rr = idx // cap + group_ids[:, None] * h
            cc = cols.reshape(groups, h * cap).gather(1, idx)
            nsel = sel.sum(1)
            done |= nsel == 0
            # One synchronization for sparse indices; selection and acceptance stay on GPU.
            selected = sel.nonzero(as_tuple=False)
            if selected.shape[0] == 0:
                break
            gg, kk = selected.unbind(1)
            active = torch.unique_consecutive(gg)
            ri, ci = rr[gg, kk], cc[gg, kk]
            values = step[ri, ci]
            dopt = opt.delta(ri, ci, values, active)
            dacc = acc.delta(ri, ci, values, active)
            pred = torch.zeros(groups, device=dev, dtype=dt)
            pred.scatter_add_(0, gg, values * G[ri, ci] + 0.5 * values.square() * H[ri, ci])
            accept = (nsel > 0) & (dopt < 0) & (dacc < 0)
            history_tensors.append(torch.stack((nsel.to(dt), pred, dopt, dacc, accept.to(dt)), dim=-1))
            accepted_values = values * accept[gg].to(dt)
            opt.apply(ri, ci, values, accept, active)
            acc.apply(ri, ci, values, accept, active)
            lattice.codes.index_put_((ri, ci), direction[ri, ci] * accept[gg].to(dt), accumulate=True)
            W.index_put_((ri, ci), accepted_values, accumulate=True)
            G[ri, ci] += H[ri, ci] * accepted_values
            used[ri, ci] |= accept[gg]
            single_reject = (~accept[gg]) & (nsel[gg] == 1)
            blocked[ri, ci] |= single_reject
            rows.scatter_add_(0, ri, accept[gg].long())
            rejects = torch.where(accept, 0, rejects + ((nsel == 1) & ~accept).long())
            size = torch.where(accept, (size * 2).clamp_max(max(1, cfg.batch_max)),
                               torch.where(nsel > 1, (nsel // 2).clamp_min(1), size))
            done |= rejects >= cfg.patience

        opt1, acc1 = opt.objective(), acc.objective()
        rounded_after = None if writeback_dtype is None else acc.objective_with_dense_delta(
            W.to(writeback_dtype).to(dt) - W)
        history = []
        if history_tensors:
            records = torch.stack(history_tensors).cpu().tolist()
            for rnd, record in enumerate(records):
                for group, (n, pred, op, ac, accepted) in enumerate(record):
                    if n:
                        history.append(dict(round=rnd, group=group, n=int(n), pred=pred,
                                            opt=op, acc=ac, accepted=bool(accepted)))
        flips = rows.reshape(groups, h).sum(1)
        a = [v["pred"] for v in history]
        b = [v["opt"] for v in history]
        corr = None
        if len(a) > 2:
            aa, bb = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
            if aa.std() > 0 and bb.std() > 0:
                corr = float(torch.corrcoef(torch.stack((aa, bb)))[0, 1])
        result = {"config": asdict(cfg), "rounds": rounds, "refreshes": refreshes,
                  "budget_per_row": budget, "flips_total": int(flips.sum()),
                  "flips_per_group": flips.tolist(), "J_opt_before": opt0.tolist(),
                  "J_opt_after": opt1.tolist(), "J_acc_before": acc0.tolist(),
                  "J_acc_after": acc1.tolist(), "history": history,
                  "accepted": sum(v["accepted"] for v in history),
                  "rejected": sum(not v["accepted"] for v in history),
                  "pred_opt_pearson": corr,
                  "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else None,
                  "J_acc_writeback_before": None if rounded_before is None else rounded_before.tolist(),
                  "J_acc_writeback_after": None if rounded_after is None else rounded_after.tolist(),
                  "moment_note": "G/H on query subset; diagonal gradient updates between exact refreshes"}
        del opt, acc
        result["time_total_s"] = time.perf_counter() - start
        return result
