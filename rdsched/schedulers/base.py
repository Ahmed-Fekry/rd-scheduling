"""Scheduler interface.  A scheduler interacts with the simulator only through
    sim.pending / sim.running / sim.feasible(...) / sim.place(j, node) / sim.migrate(j, node)
and reports its coordination cost through add_msgs()."""
from __future__ import annotations
import numpy as np


class Scheduler:
    name = "base"

    def __init__(self, thermal_aware: bool = False, sla_aware: bool = True):
        self.thermal_aware = thermal_aware
        self.sla_aware = sla_aware
        self.msgs_this_tick = (0.0, 0.0)

    # --- hooks -------------------------------------------------------------------
    def reset(self, sim):
        self.msgs_this_tick = (0.0, 0.0)

    def schedule(self, sim, t):          # place pending jobs
        raise NotImplementedError

    def migrate(self, sim, t):           # optionally move running jobs
        pass

    def snapshot(self) -> dict:          # per-node arrays for figures
        return {}

    # --- helpers -----------------------------------------------------------------
    def add_msgs(self, total: float, max_entity: float):
        """total = messages sent this tick; max_entity = load on the busiest single entity (node or controller)."""
        self.msgs_this_tick = (self.msgs_this_tick[0] + total, max(self.msgs_this_tick[1], max_entity))

    @staticmethod
    def by_deadline(sim):
        J = sim.J
        return sorted(sim.pending, key=lambda j: J["arrival"][j] + J["sla"][j])

    def central_msgs(self, sim, n_decisions):
        """Centralised control: every node reports its state to the controller and receives decisions."""
        self.add_msgs(sim.N + n_decisions, sim.N + n_decisions)
