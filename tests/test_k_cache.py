import torch

from src.attention.k_stats import KPassCache, k_group_statistics
from tests.test_qk_math import make_problem


def test_cached_sparse_updates_and_moments_match_full_gqa():
    p = make_problem(seed=41, n_seq=3)
    geom = p["geom"]
    positions = [torch.tensor([1, 3, 6, 10]) for _ in p["xs"]]
    subset = [t[torch.tensor([0, 2])] for t in positions]
    common = dict(cos=p["cos"], sin=p["sin"], geom=geom, Wq=p["Wq"], bq=p["bq"],
                  Wk=p["Wk"], bk=p["bk"], Wq_hat=p["Wq_hat"])
    cache = KPassCache.build(lambda i: p["xs"][i], positions, subset,
                             Wk_hat=p["Wk_hat"], device="cpu", dtype=torch.float64,
                             query_chunk=2, **common)
    ref = [k_group_statistics(x, p["cos"], p["sin"], geom, p["Wq"], p["bq"],
                              p["Wk"], p["bk"], p["Wq_hat"], p["Wk_hat"], t,
                              moments=True) for x, t in zip(p["xs"], subset)]
    g, h = cache.gradient_hessian(True)
    torch.testing.assert_close(g, torch.stack([v[1] for v in ref]).mean(0))
    torch.testing.assert_close(h, torch.stack([v[2] for v in ref]).mean(0))
    rows = torch.tensor([0, 1, 7, 9])
    cols = torch.tensor([1, 4, 3, 6])
    values = torch.tensor([0.04, -0.07, 0.02, 0.03], dtype=torch.float64)
    delta = torch.zeros_like(p["Wk_hat"])
    delta[rows, cols] = values
    def objective(w):
        return torch.stack([k_group_statistics(x, p["cos"], p["sin"], geom, p["Wq"],
            p["bq"], p["Wk"], p["bk"], p["Wq_hat"], w, t)[0]
            for x, t in zip(p["xs"], positions)]).mean(0)
    before = objective(p["Wk_hat"])
    torch.testing.assert_close(cache.objective(), before)
    torch.testing.assert_close(cache.delta(rows, cols, values), objective(p["Wk_hat"] + delta) - before)
    torch.testing.assert_close(cache.delta(rows[:2], cols[:2], values[:2], torch.tensor([0])),
                               cache.delta(rows[:2], cols[:2], values[:2]))
    torch.testing.assert_close(cache.delta(rows[2:], cols[2:], values[2:], torch.tensor([1])),
                               cache.delta(rows[2:], cols[2:], values[2:]))
    accepted = torch.tensor([True, False])
    cache.apply(rows[:2], cols[:2], values[:2], accepted, torch.tensor([0]))
    delta[geom.head_dim:] = 0
    torch.testing.assert_close(cache.objective(), objective(p["Wk_hat"] + delta))
    refreshed = [k_group_statistics(x, p["cos"], p["sin"], geom, p["Wq"], p["bq"],
                 p["Wk"], p["bk"], p["Wq_hat"], p["Wk_hat"] + delta, t,
                 moments=True) for x, t in zip(p["xs"], subset)]
    new_g, new_h = cache.gradient_hessian(True)
    torch.testing.assert_close(new_g, torch.stack([v[1] for v in refreshed]).mean(0))
    torch.testing.assert_close(new_h, h)
    torch.testing.assert_close(cache.delta(rows, cols, -values), objective(p["Wk_hat"] + delta -
        torch.zeros_like(delta).index_put((rows, cols), values)) - cache.objective())
