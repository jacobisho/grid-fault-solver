"""N-1 screening: take out one branch at a time, solve again, rank what goes wrong."""
from dataclasses import dataclass, field

import numpy as np

from .loadflow import NotConverged, solve


@dataclass
class Outage:
    branch: str
    converged: bool = True
    lost_mw: float = 0.0                       # load cut off from the grid
    lost_buses: list = field(default_factory=list)
    overloads: list = field(default_factory=list)     # (branch, loading)
    voltages: list = field(default_factory=list)      # (bus, pu)
    max_loading: float = 0.0
    min_v: float = 1.0
    overload_index: float = 0.0                # sum of loading above 100 %
    voltage_index: float = 0.0                 # sum of pu outside limits


def screen(net, method="nr"):
    out = []
    for k, br in enumerate(net.branches):
        if not br.on:
            continue
        case = net.copy()
        case.branches[k].on = False
        o = Outage(br.name)
        alive = case.angles_from_slack()
        if len(alive) < case.n:
            o.lost_buses = sorted(set(case.idx) - set(alive))
            o.lost_mw = sum(case.bus(b).pd for b in o.lost_buses)
            case = case.keep(alive)
        try:
            r = solve(case, method)
        except NotConverged:
            o.converged = False
            out.append(o)
            continue
        load = np.nan_to_num(r.loading)
        o.max_loading, o.min_v = load.max(), r.vm.min()
        o.overloads = [(b.name, l) for b, l in zip(case.branches, load) if l > 1]
        o.voltages = [(b.id, v) for b, v in zip(case.buses, r.vm)
                      if v < b.vmin - 1e-6 or v > b.vmax + 1e-6]
        o.overload_index = sum(l - 1 for _, l in o.overloads)
        o.voltage_index = sum(max(case.bus(b).vmin - v, v - case.bus(b).vmax)
                              for b, v in o.voltages)
        out.append(o)
    return out


def rank(outages, by="overload"):
    """Worst first. A case that will not solve goes on top, since it may mean voltage collapse."""
    key = {"overload": lambda o: (not o.converged, o.overload_index, o.max_loading),
           "voltage": lambda o: (not o.converged, o.voltage_index, -o.min_v)}[by]
    return sorted(outages, key=key, reverse=True)


def load_margin(net, branch, step=0.01, top=1.5):
    """Largest share of load and generation that still solves with one branch out, stepping up
    from half load. Used when the full-load case will not solve."""
    best = None
    for s in np.arange(0.5, top, step):
        c = net.copy()
        c.branch(branch).on = False
        for b in c.buses:
            b.pd, b.qd = b.pd * s, b.qd * s
        for g in c.gens:
            g.p *= s
        try:
            solve(c)
        except NotConverged:
            break
        best = round(float(s), 2)
    return best
