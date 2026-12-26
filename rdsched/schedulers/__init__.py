from .base import Scheduler
from .baselines import LocalOnly, RoundRobin, LeastLoaded, CarbonGreedy
from .rd_scheduler import RDScheduler
from .milp import MILPScheduler
from .marl import MARLLite
from ..rd_model import RDParams

ALL = ["Local", "RoundRobin", "LeastLoaded", "CarbonGreedy", "DiffLB", "MARL-lite", "MILP", "RD"]


def build_scheduler(kind: str, **kw):
    """Factory.  kw is forwarded to the constructor (for RD: rd=dict(...) overrides RDParams fields)."""
    rd = kw.pop("rd", None)
    thermal_all = kw.pop("thermal_all", False)           # give every baseline the thermal filter (fairness run)
    if kind == "Local":        s = LocalOnly(**kw)
    elif kind == "RoundRobin": s = RoundRobin(**kw)
    elif kind == "LeastLoaded": s = LeastLoaded(**kw)
    elif kind == "CarbonGreedy": s = CarbonGreedy(**kw)
    elif kind == "DiffLB":     s = RDScheduler(mode="lb", thermal_aware=False, use_locality=False, name="DiffLB", **kw)
    elif kind == "MARL-lite":  s = MARLLite(**kw)
    elif kind == "MILP":       s = MILPScheduler(**kw)
    elif kind == "RD":
        rd = dict(rd or {})
        params = RDParams.turing(**rd) if rd.pop("preset", None) == "turing" else RDParams(**rd)
        kw.setdefault("migration", False)                 # live migration raised carbon (see run_real.py ablation); opt in with migration=True
        s = RDScheduler(params=params, **kw)
    else: raise ValueError(kind)
    if thermal_all and kind not in ("RD", "MILP"):
        s.thermal_aware = True
    return s
