"""How much rooftop solar can the feeder take before voltage, thermal or protection limits?"""
from dataclasses import dataclass
from math import acos, tan

import numpy as np

from .faults import FaultStudy
from .loadflow import NotConverged, solve
from .relays import audit, coordinate, reach
from .ybus import branch_currents

MIN_MARGIN = 0.25     # seconds between relays that is still accepted once solar is added


@dataclass
class Point:
    mw: float
    vmax: float
    vmin: float
    loading: float
    reverse: float        # MW flowing back through the station transformer over its rating
    tap: float
    r1_amps: float        # load current at the feeder breaker, either direction


def shares(net, where):
    """Split of the solar between buses: "end" is all at the last medium voltage bus, "spread"
    follows the load."""
    if where == "end":
        return {7: 1.0}
    kv = net.bus(net.extra["station_bus"]).kv
    load = {b.id: b.pd for b in net.buses if b.kv == kv and b.pd}
    return {b: p / sum(load.values()) for b, p in load.items()}


def with_solar(net, mw, split, pf=1.0, load_scale=1.0):
    """pf below 1 means the inverters absorb reactive power."""
    c = net.copy()
    for b in c.buses:
        b.pd, b.qd = b.pd * load_scale, b.qd * load_scale
    for bus, s in split.items():
        c.bus(bus).pd -= mw * s
        c.bus(bus).qd += mw * s * tan(acos(pf))
    return c


def regulate(net):
    """Move the station transformer tap changer until the station bus is nearest its set point."""
    s = net.extra
    br, i = net.branch(s["station_transformer"]), net.idx[s["station_bus"]]
    step, top = s["tap_step"], s["tap_steps"]
    for _ in range(10):
        r = solve(net)
        n = round((br.tap - 1) / step)
        new = int(np.clip(n + round((r.vm[i] - s["station_setpoint"]) / step), -top, top))
        if new == n:
            break
        br.tap = 1 + new * step
    return solve(net)


def operate(net, mw, split, pf=1.0, load_scale=None):
    c = with_solar(net, mw, split, pf, net.extra["light_load"] if load_scale is None else load_scale)
    try:
        r = regulate(c)
    except NotConverged:      # no operating point exists, the feeder cannot carry this much
        return Point(mw, np.nan, np.nan, np.inf, np.inf, np.nan, np.inf)
    kt = next(i for i, b in enumerate(c.branches) if b.name == net.extra["station_transformer"])
    mv = [i for i, b in enumerate(c.buses) if b.kv == c.bus(net.extra["station_bus"]).kv]
    feeder = next(i for i, b in enumerate(c.branches) if b.name == c.relays[0]["branch"])
    lines = [i for i, b in enumerate(c.branches) if b.is_line]
    return Point(mw, r.vm[mv].max(), r.vm[mv].min(), r.loading[lines].max(),
                 -r.flows[kt, 0].real / c.branches[kt].rate, c.branches[kt].tap,
                 np.abs(branch_currents(c, r.V)[feeder]).max() * c.ibase(c.extra["station_bus"]))


def inverter_currents(net, mw, split, lag_deg):
    """Fault current from the inverters: fixed size, lagging the pre-fault voltage by lag_deg."""
    size = net.extra["inverter_fault_pu"] * mw / net.base
    shift = net.angles_from_slack()
    return {b: size * s * np.exp(-1j * np.radians(shift[b] + lag_deg)) for b, s in split.items()}


def protection(net, relays, mw, split):
    """Worst values over the inverter current angle, which depends on the inverter's controls."""
    back, own, backup, margin = 0.0, np.inf, np.inf, np.inf
    r1 = relays["R1"]
    for lag in (0, 30, 60, 90):
        st = FaultStudy(net, inject=inverter_currents(net, mw, split, lag))
        # fault on a neighbouring feeder at the station bus: what R1 sees is only the solar
        f = st.run(net.extra["station_bus"], "3ph")
        amps = np.abs(f.branch_abc(r1.branch)).max() * net.ibase(f.bus)
        back = max(back, amps / r1.pickup)
        a, b = reach(net, relays, st)["R1"]
        own, backup = min(own, a), min(backup, b)
        margin = min(margin, min(c.margin for c in audit(net, relays, st)))
    return dict(backfeed=back, own=own, backup=backup, margin=margin)


def first_over(values, mws, limit):
    """Last MW step before the value first passes the limit, or None if it never does."""
    for k, v in enumerate(values):
        if v > limit:
            return mws[k - 1] if k else 0.0
    return None


def study(net, step=0.25, top=40.0):
    """Sweep solar size for four cases. Returns the sweep and, for each case, the last size that
    passes each check."""
    s = net.extra
    mws = np.arange(0, top + step / 2, step)
    relays = coordinate(net)
    out = {}
    for name, where, pf in (("end, unity pf", "end", 1.0), ("end, 0.95 absorbing", "end", 0.95),
                            ("spread, unity pf", "spread", 1.0),
                            ("spread, 0.95 absorbing", "spread", 0.95)):
        split = shares(net, where)
        pts = [operate(net, m, split, pf) for m in mws]
        # inverter fault current is taken as the same for both power factors
        prot = [protection(net, relays, m, split) for m in mws[::4]]
        limits = {
            "voltage above 1.06": first_over([p.vmax for p in pts], mws, s["vhigh"]),
            "line rating": first_over([p.loading for p in pts], mws, 1.0),
            "station reverse power 60 %": first_over([p.reverse for p in pts], mws,
                                                     s["reverse_share"]),
            "R1 trips on export": first_over([p.r1_amps for p in pts], mws, relays["R1"].pickup),
            "R1 picks up for a neighbour's fault": first_over([p["backfeed"] for p in prot],
                                                              mws[::4], 1.0),
            "relay margin under 0.25 s": first_over([-p["margin"] for p in prot], mws[::4],
                                                    -MIN_MARGIN),
        }
        out[name] = dict(points=pts, protection=prot, limits=limits)
    return mws, out


def set_point_effect(net, set_points=(1.02, 1.03, 1.04, 1.05), step=0.25, top=30.0):
    """Voltage-only limit with all solar at the end, for different station voltage settings.
    Also gives the lowest feeder voltage at peak load without solar."""
    mws, rows = np.arange(0, top + step / 2, step), []
    for sp in set_points:
        c = net.copy(extra={**net.extra, "station_setpoint": sp})
        split = shares(c, "end")
        lim = [first_over([operate(c, m, split, pf).vmax for m in mws], mws, net.extra["vhigh"])
               for pf in (1.0, 0.95)]
        rows.append((sp, operate(c, 0, split, load_scale=1.0).vmin, *lim))
    return rows
