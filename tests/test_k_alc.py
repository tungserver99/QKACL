import torch

from src.attention.k_stats import k_statistics, k_group_statistics
from src.attention.geometry import AttnGeometry
from tests.test_qk_math import make_problem, brute_J


def test_k_gradient_and_diagonal_match_finite_differences():
    p = make_problem(seed=12)
    g = p["geom"]
    args = (p["xs"][0], p["cos"], p["sin"], g, p["Wq"], p["bq"],
            p["Wk"], p["bk"], p["Wq_hat"])
    w = p["Wk_hat"]
    tq = torch.tensor([1, 3, 7, 10])
    j, grad, diag = k_statistics(*args, w, tq, moments=True, query_chunk=2)
    for row, col in [(0, 1), (6, 3), (9, 4)]:
        d = torch.zeros_like(w)
        d[row, col] = 0.03
        jp = k_statistics(*args, w + d, tq, moments=False)[0]
        jm = k_statistics(*args, w - d, tq, moments=False)[0]
        torch.testing.assert_close(jp - j, 0.03 * grad[row, col] + 0.5 * 0.03**2 * diag[row, col])
        torch.testing.assert_close(jp + jm - 2*j, 0.03**2 * diag[row, col])
    assert diag.min() >= -1e-12


def test_k_group_objective_and_multiflip_match_independent_rope_bruteforce():
    p = make_problem(seed=17)
    g = p["geom"]
    tq = torch.tensor([1, 4, 8, 10])
    args = (p["xs"][0], p["cos"], p["sin"], g, p["Wq"], p["bq"],
            p["Wk"], p["bk"], p["Wq_hat"])
    w = p["Wk_hat"]
    j, grad, diag = k_group_statistics(*args, w, tq, moments=True, query_chunk=1)
    brute = brute_J(p, p["xs"][0], tq, p["Wq_hat"]).mean(1).reshape(2, 2).sum(1)
    torch.testing.assert_close(j, brute)
    delta = torch.zeros_like(w)
    delta[0, 1], delta[2, 3], delta[7, 5] = 0.08, -0.05, 0.07
    p1 = dict(p, Wk_hat=w + delta)
    brute1 = brute_J(p1, p["xs"][0], tq, p["Wq_hat"]).mean(1).reshape(2, 2).sum(1)
    j1 = k_group_statistics(*args, w + delta, tq, query_chunk=3)[0]
    torch.testing.assert_close(j1 - j, brute1 - brute, atol=1e-12, rtol=1e-9)
    j2, g2, h2 = k_group_statistics(*args, w, tq, moments=True, query_chunk=4)
    torch.testing.assert_close(grad, g2)
    torch.testing.assert_close(diag, h2)
    torch.testing.assert_close(j, j2)


def test_key_pass_lattice_and_acceptance_invariants():
    from src.post_correction.k_alc import KALCConfig, KLatticeCorrector
    from src.post_correction.qk_alc import LatticeHandle
    from src.quantization.base import groupwise_quantize, LatticeState

    p = make_problem(seed=23, n_seq=5)
    st = groupwise_quantize(p["Wk"], 3, 5)
    lat = LatticeHandle.from_lattice_state(LatticeState(st, torch.ones(p["d"])))
    for field in ("codes", "pre", "zp", "scale_eff"):
        setattr(lat, field, getattr(lat, field).double())
    before = lat.codes.clone()
    scales, zeros = lat.scale_eff.clone(), lat.zp.clone()
    q = p["Wq_hat"].clone()
    xs = p["xs"]
    corr = KLatticeCorrector(KALCConfig(max_flip_percent=0.5, queries_per_seq=8,
        moment_queries_per_seq=8, accept_queries_per_seq=8, batch_init=2,
        batch_max=4, max_rounds=12, patience=3, query_chunk=2))
    log = corr.correct(geom=p["geom"], cos=p["cos"], sin=p["sin"],
        opt_x=lambda i: xs[i], n_opt=3, acc_x=lambda i: xs[i+3], n_acc=2,
        Wq_fp=p["Wq"], bq=p["bq"], Wk_fp=p["Wk"], bk=p["bk"], Wq_hat=q, lattice=lat)
    diff = lat.codes - before
    assert log["flips_total"] > 0
    direction = torch.sign(lat.pre - before)
    direction[direction == 0] = 1
    assert torch.equal(diff[diff != 0], direction[diff != 0])
    assert int((diff != 0).sum(1).max()) <= 5
    assert int((diff != 0).sum()) == log["flips_total"]
    assert lat.codes.min() >= 0 and lat.codes.max() <= 7
    assert torch.equal(scales, lat.scale_eff) and torch.equal(zeros, lat.zp)
    assert torch.equal(q, p["Wq_hat"])
    assert all(a <= b + 1e-12 for a, b in zip(log["J_acc_after"], log["J_acc_before"]))
    assert all(v["opt"] < 0 and v["acc"] < 0 for v in log["history"] if v["accepted"])
