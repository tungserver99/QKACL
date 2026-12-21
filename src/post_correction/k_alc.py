"""Key correction with exact, independent per-KV-group batch tests."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import torch

from src.attention.k_stats import k_group_statistics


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
        self.last_opt_queries, self.last_accept_queries = [], []
        moments_pos = []
        for i in range(n_opt):
            T = opt_x(i).shape[0]
            full, sub = self._positions(T, cfg.queries_per_seq, cfg.seed * 1_000_003 + i,
                                        cfg.moment_queries_per_seq)
            self.last_opt_queries.append(full.to(dev))
            moments_pos.append(sub.to(dev))
        for i in range(n_acc):
            T = acc_x(i).shape[0]
            self.last_accept_queries.append(self._positions(
                T, cfg.accept_queries_per_seq, cfg.seed * 1_000_003 + 500_009 + i).to(dev))

        def evaluate(weight, source, positions, moments=False):
            total = 0
            grad = diag = None
            count = 0
            for i, tq in enumerate(positions):
                x = source(i).to(dev, dt)
                j, g, hh = k_group_statistics(
                    x, cos, sin, geom, Wq_fp, bq, Wk_fp, bk, Wq_hat,
                    weight, tq, moments=moments, query_chunk=cfg.query_chunk)
                total = total + j * tq.numel()
                if moments:
                    grad = (0 if grad is None else grad) + g * tq.numel()
                    diag = (0 if diag is None else diag) + hh * tq.numel()
                count += tq.numel()
            return total / count, None if grad is None else grad / count, None if diag is None else diag / count

        opt0, _, _ = evaluate(W, opt_x, self.last_opt_queries)
        acc0, _, _ = evaluate(W, acc_x, self.last_accept_queries)
        rounded_before = None
        if writeback_dtype is not None:
            rounded_before = evaluate(W.to(writeback_dtype).to(dt), acc_x, self.last_accept_queries)[0]
        opt, acc = opt0.clone(), acc0.clone()
        _, G, H = evaluate(W, opt_x, moments_pos, True)
        direction = torch.sign(lattice.pre - lattice.codes)
        direction = torch.where(direction == 0, 1, direction)
        target = lattice.codes + direction
        valid = (target >= lattice.min_int) & (target <= lattice.max_int)
        step = direction * lattice.scale_eff
        used, blocked = torch.zeros_like(valid), torch.zeros_like(valid)
        rows = torch.zeros(W.shape[0], dtype=torch.long, device=dev)
        budget = int(cfg.max_flip_percent * d)
        size = [max(1, cfg.batch_init)] * groups
        rejects = [0] * groups
        done = [False] * groups
        history = []
        rounds = refreshes = 0
        for rnd in range(cfg.max_rounds if budget > 0 else 0):
            rounds = rnd + 1
            if rnd and rnd % cfg.refresh_every == 0:
                _, G, _ = evaluate(W, opt_x, moments_pos, True)
                refreshes += 1
            score = step * G + 0.5 * step.square() * H
            masks = torch.zeros_like(valid)
            for group in range(groups):
                if done[group]:
                    continue
                sl = slice(group * h, (group + 1) * h)
                available = valid[sl] & ~used[sl] & ~blocked[sl] & (rows[sl, None] < budget)
                scores = score[sl].masked_fill(~available | (score[sl] >= 0), torch.inf)
                cap = min(cfg.row_cap, d)
                vals, idx = scores.topk(cap, dim=1, largest=False)
                vals = vals.masked_fill(torch.arange(cap, device=dev)[None] >=
                                        (budget - rows[sl])[:, None], torch.inf)
                n = min(size[group], vals.numel())
                v, ix = vals.flatten().topk(n, largest=False)
                rr = ix // cap
                cc = idx[rr, ix % cap]
                good = torch.isfinite(v)
                masks[group * h + rr[good], cc[good]] = True
                if not bool(good.any()):
                    done[group] = True
            if not bool(masks.any()):
                break
            delta = torch.where(masks, step, 0)
            opt_new, _, _ = evaluate(W + delta, opt_x, self.last_opt_queries)
            acc_new, _, _ = evaluate(W + delta, acc_x, self.last_accept_queries)
            pred = (delta * G + 0.5 * delta.square() * H).reshape(groups, -1).sum(1)
            # G/H use the same sampled subset. Exact tests use the full opt set.
            do = (opt_new < opt) & (acc_new < acc)
            for group in range(groups):
                sl = slice(group * h, (group + 1) * h)
                count = int(masks[sl].sum())
                if not count:
                    continue
                accepted = bool(do[group])
                history.append({"round": rnd, "group": group, "n": count,
                                "pred": float(pred[group]), "opt": float(opt_new[group] - opt[group]),
                                "acc": float(acc_new[group] - acc[group]), "accepted": accepted})
                if accepted:
                    rejects[group] = 0
                    size[group] = min(cfg.batch_max, size[group] * 2)
                elif count == 1:
                    blocked[sl] |= masks[sl]
                    rejects[group] += 1
                    done[group] = rejects[group] >= cfg.patience
                else:
                    size[group] = max(1, count // 2)
            accepted_mask = masks & do.repeat_interleave(h)[:, None]
            update = torch.where(accepted_mask, step, 0)
            lattice.codes += torch.where(accepted_mask, direction, 0)
            W += update
            # Approximate gradient between exact refreshes. Acceptance is always exact.
            G += H * update
            used |= accepted_mask
            rows += accepted_mask.sum(1)
            opt = torch.where(do, opt_new, opt)
            acc = torch.where(do, acc_new, acc)
        flips = rows.reshape(groups, h).sum(1)
        rounded_after = None
        if writeback_dtype is not None:
            rounded_after = evaluate(W.to(writeback_dtype).to(dt), acc_x, self.last_accept_queries)[0]
        pred = [v["pred"] for v in history]
        actual = [v["opt"] for v in history]
        corr = None
        if len(pred) > 2:
            a, b = W.new_tensor(pred), W.new_tensor(actual)
            if a.std() > 0 and b.std() > 0:
                corr = float(torch.corrcoef(torch.stack((a, b)))[0, 1])
        return {"config": asdict(cfg), "rounds": rounds, "refreshes": refreshes,
                "budget_per_row": budget, "flips_total": int(flips.sum()),
                "flips_per_group": flips.tolist(), "J_opt_before": opt0.tolist(),
                "J_opt_after": opt.tolist(), "J_acc_before": acc0.tolist(),
                "J_acc_after": acc.tolist(), "history": history,
                "accepted": sum(v["accepted"] for v in history),
                "rejected": sum(not v["accepted"] for v in history),
                "pred_opt_pearson": corr, "time_total_s": time.perf_counter() - start,
                "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else None,
                "J_acc_writeback_before": None if rounded_before is None else rounded_before.tolist(),
                "J_acc_writeback_after": None if rounded_after is None else rounded_after.tolist(),
                "moment_note": "G/H on query subset; diagonal gradient updates between exact refreshes"}
