import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from rdsched.graph import make_topology
from rdsched.rd_model import RDModel, RDParams, turing_report
from common import Scenario, run_one

def test_laplacian():
    for kind in ["ring", "grid", "geo_knn", "scale_free", "small_world"]:
        t = make_topology(kind, 25, 0)
        assert np.allclose(t.L.toarray().sum(1), 0)
        ev = t.laplacian_spectrum()
        assert ev.min() > -1e-9 and ev.max() <= 2 + 1e-9
        assert (t.hops < 10**6).all()               # connected

def test_three_rack_laplacian():
    import scipy.sparse as sp
    A = np.array([[0,1,0],[1,0,1],[0,1,0]]); L = np.diag(A.sum(1)) - A
    assert np.allclose(L, [[1,-1,0],[-1,2,-1],[0,-1,1]])

def test_nonneg_and_bounded():
    t = make_topology("geo_knn", 30, 1); p = RDParams(); m = RDModel(t.L, p); m.check()
    rng = np.random.default_rng(0)
    for _ in range(500):
        m.step(rng.random(30), rng.random(30), 1.5 * rng.random(30))
        assert (m.u >= 0).all() and (m.v >= 0).all()
    assert m.u.max() <= max(1.0, p.u_bound) + 1e-6

def test_turing_preset_unstable():
    t = make_topology("geo_knn", 64, 0)
    reps = turing_report(RDParams.turing(), t.laplacian_spectrum(), s=0.6, loc=0.3, sigma=0.4)
    assert any(r["turing_unstable"] for r in reps)

def test_all_schedulers_run():
    sc = Scenario(n_nodes=8, horizon=60, load=0.6)
    for s in ["Local", "RoundRobin", "LeastLoaded", "CarbonGreedy", "DiffLB", "MARL-lite", "MILP", "RD"]:
        m = run_one(sc, s, 0, marl_train_episodes=1)
        assert 0 <= m["sla_violation"] <= 1 and m["carbon_kg"] > 0
