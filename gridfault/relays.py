"""Overcurrent relay settings for a radial feeder: pickup, time dial, and a check on real faults."""
from dataclasses import dataclass
from math import ceil

import numpy as np

from .faults import A, FaultStudy
from .loadflow import solve

# t = TMS * k / ((I / pickup) ** alpha - 1)
CURVES = {"SI": (0.14, 0.02), "VI": (13.5, 1.0), "EI": (80.0, 2.0)}
CTI = 0.3               # seconds wanted between a relay and the one behind it
LOAD_MARGIN = 1.5       # phase pickup over peak load (or over transformer rating)
GROUND_SHARE = 0.2      # ground pickup as a share of phase pickup, room for unbalanced load
STEP_A, STEP_TMS, MIN_TMS = 10, 0.01, 0.05
MAX_MULTIPLE = 20       # above this many times pickup the curve goes flat


@dataclass
class Relay:
    name: str
    branch: int             # index into net.branches, the relay looks from the "from" bus
    zone: list              # buses it is the first relay to clear
    backs_up: list
    curve: str
    pickup: float
    ground_pickup: float
    tms: float = MIN_TMS
    ground_tms: float = MIN_TMS

    def times(self, phase_a, ground_a):
        return (op_time(phase_a, self.pickup, self.tms, self.curve),
                op_time(ground_a, self.ground_pickup, self.ground_tms, self.curve))


def op_time(amps, pickup, tms, curve):
    """Operating time in seconds, infinite at or below pickup."""
    k, alpha = CURVES[curve]
    m = np.asarray(amps, float) / pickup
    with np.errstate(divide="ignore"):
        t = np.where(m > 1, tms * k / (np.clip(m, 1, MAX_MULTIPLE) ** alpha - 1), np.inf)
    return t if t.ndim else float(t)


def seen_by(net, relay, fault):
    """Largest phase current and 3I0 at the relay, amps. A fault at the relay's own bus is taken
    to be just past the relay, on the feeder side."""
    br = net.branches[relay.branch]
    i = fault.b012[relay.branch, 0]
    if fault.bus == br.f:
        i = i + fault.i012
    ib = net.ibase(br.f)
    return np.abs(A @ i).max() * ib, 3 * abs(i[0]) * ib


def _tms_needed(up, down, faults, net, element):
    """Smallest time dial that keeps `up` at least CTI slower than `down` for these faults."""
    need = MIN_TMS
    for f in faults:
        iu, idn = seen_by(net, up, f)[element], seen_by(net, down, f)[element]
        pick = (up.pickup, up.ground_pickup)[element]
        unit = op_time(iu, pick, 1.0, up.curve)
        t_down = down.times(idn, idn)[element]
        if np.isfinite(unit) and np.isfinite(t_down):
            need = max(need, (t_down + CTI) / unit)
    return round(ceil(need / STEP_TMS - 1e-9) * STEP_TMS, 2)


def zone_faults(study, zone, kinds=("3ph", "ll", "lg", "llg")):
    return [study.run(b, k) for b in zone for k in kinds]


def coordinate(net, curve="VI", study=None):
    """Pick settings, working from the far end of the feeder back to the station."""
    study = study or FaultStudy(net)
    load_a = solve(net).loading
    relays = {}
    for d in net.relays:
        k = next(i for i, b in enumerate(net.branches) if b.name == d["branch"])
        br = net.branches[k]
        amps = br.rate / net.base * net.ibase(br.f) * (1.0 if not br.is_line else load_a[k])
        pickup = ceil(LOAD_MARGIN * amps / STEP_A) * STEP_A
        ground = max(2 * STEP_A, ceil(GROUND_SHARE * pickup / STEP_A) * STEP_A)
        relays[d["name"]] = Relay(d["name"], k, d["trips_for"], d["backs_up"], curve, pickup, ground)

    done = set()

    def set_dial(r):
        for name in r.backs_up:
            down = relays[name]
            if name not in done:
                set_dial(down)
            faults = zone_faults(study, down.zone)
            r.tms = max(r.tms, _tms_needed(r, down, faults, net, 0))
            r.ground_tms = max(r.ground_tms, _tms_needed(r, down, faults, net, 1))
        done.add(r.name)

    for r in relays.values():
        if r.name not in done:
            set_dial(r)
    return relays


@dataclass
class Check:
    primary: str
    backup: str
    bus: int
    kind: str
    t_primary: float
    t_backup: float

    @property
    def margin(self):
        return self.t_backup - self.t_primary


def audit(net, relays, study=None):
    """Run every fault type at every bus of every zone and time both relays. Each relay trips on
    whichever of its phase and ground elements is faster."""
    study = study or FaultStudy(net)
    out = []
    for up in relays.values():
        for name in up.backs_up:
            down = relays[name]
            for f in zone_faults(study, down.zone):
                t1 = min(down.times(*seen_by(net, down, f)))
                t2 = min(up.times(*seen_by(net, up, f)))
                out.append(Check(name, up.name, f.bus, f.kind, t1, t2))
    return out


def reach(net, relays, study=None):
    """Smallest phase fault current in each relay's own zone and in the zones it backs up, over its
    pickup. Below 1 the relay does not see the fault at all."""
    study = study or FaultStudy(net)
    out = {}
    for r in relays.values():
        def ratio(zone):
            return min(seen_by(net, r, f)[0] for f in zone_faults(study, zone, ("ll", "3ph"))) / r.pickup
        out[r.name] = (ratio(r.zone), min([ratio(relays[d].zone) for d in r.backs_up], default=None))
    return out
