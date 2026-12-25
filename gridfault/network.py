"""Network data: buses, branches and generators, read from JSON.

Everything is stored in per unit on one system MVA base. Lines may be given in ohms per km
and transformers on their own rating. They are converted here, once.
"""
import json
from dataclasses import dataclass, field, replace
from math import sqrt
from pathlib import Path

DATA = Path(__file__).parent / "data"


@dataclass
class Bus:
    id: int
    kv: float
    name: str = ""
    pd: float = 0.0       # load, MW and Mvar
    qd: float = 0.0
    gs: float = 0.0       # shunt, MW and Mvar at 1.0 pu (positive bs is a capacitor)
    bs: float = 0.0
    vmin: float = 0.95
    vmax: float = 1.10
    xy: tuple = (0.0, 0.0)


@dataclass
class Gen:
    bus: int
    p: float = 0.0
    v: float = 1.0
    qmin: float = -1e9
    qmax: float = 1e9
    slack: bool = False
    z1: complex = 0.2j    # impedance behind the internal voltage, used for faults only
    z2: complex = 0.2j
    z0: complex = 0.1j
    grounded: bool = True


@dataclass
class Branch:
    name: str
    f: int
    t: int
    z1: complex
    z0: complex
    b: float = 0.0
    tap: float = 1.0      # off-nominal ratio, on the "from" side
    shift: float = 0.0    # degrees by which the "to" side lags the "from" side
    conn: str = "line"    # "line", or windings such as "YNyn", "Dyn", "YNd"
    zn: complex = 0j      # neutral-to-ground impedance of the grounded winding(s), total
    rate: float = 0.0     # MVA at nominal voltage, 0 means no rating
    on: bool = True

    @property
    def is_line(self):
        return self.conn == "line"

    @property
    def grounded_sides(self):
        """(from grounded, to grounded) for a transformer."""
        return self.conn.startswith("YN"), self.conn.endswith("yn")

    @property
    def delta_sides(self):
        return self.conn.startswith("D"), self.conn.endswith("d")


CONNECTIONS = {a + b for a in ("YN", "Y", "D") for b in ("yn", "y", "d")}


@dataclass
class Network:
    name: str
    base: float
    buses: list
    branches: list
    gens: list
    notes: str = ""
    relays: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.idx = {b.id: i for i, b in enumerate(self.buses)}
        if len(self.idx) != len(self.buses):
            raise ValueError("duplicate bus id")
        for br in self.branches:
            if br.f not in self.idx or br.t not in self.idx:
                raise ValueError(f"branch {br.name} connects to a bus that does not exist")
            if not br.is_line and br.conn not in CONNECTIONS:
                raise ValueError(f"branch {br.name}: unknown winding connection {br.conn}")
        if sum(g.slack for g in self.gens) != 1:
            raise ValueError("need exactly one slack generator")

    @property
    def n(self):
        return len(self.buses)

    @property
    def slack(self):
        return next(self.idx[g.bus] for g in self.gens if g.slack)

    def bus(self, bus_id):
        return self.buses[self.idx[bus_id]]

    def branch(self, name):
        return next(b for b in self.branches if b.name == name)

    def ibase(self, bus_id):
        """Base current in amps at a bus."""
        return self.base * 1e3 / (sqrt(3) * self.bus(bus_id).kv)

    def copy(self, **changes):
        parts = {k: [replace(x) for x in getattr(self, k)] for k in ("buses", "branches", "gens")}
        return replace(self, **{**parts, **changes})

    def neighbours(self):
        adj = {b.id: [] for b in self.buses}
        for br in self.branches:
            if br.on:
                adj[br.f].append((br.t, br.shift))
                adj[br.t].append((br.f, -br.shift))
        return adj

    def angles_from_slack(self):
        """Walk out from the slack bus. Returns {bus id: transformer lag in degrees} for every
        bus that can be reached, so it also tells which buses are still connected."""
        adj, start = self.neighbours(), self.buses[self.slack].id
        lag, todo = {start: 0.0}, [start]
        while todo:
            a = todo.pop()
            for b, s in adj[a]:
                if b not in lag:
                    lag[b] = lag[a] + s
                    todo.append(b)
        return lag

    def keep(self, ids):
        """The part of the network made of the given buses."""
        ids = set(ids)
        c = self.copy()
        return replace(c, buses=[b for b in c.buses if b.id in ids],
                       branches=[b for b in c.branches if b.f in ids and b.t in ids],
                       gens=[g for g in c.gens if g.bus in ids])


def _line(d, base, kv):
    if "km" in d:
        zb = kv ** 2 / base
        k = d["km"] / zb
        z1, z0 = complex(d["r"], d["x"]) * k, complex(d["r0"], d["x0"]) * k
        b = d.get("b_us", 0.0) * 1e-6 * d["km"] * zb
        rate = sqrt(3) * kv * d["amps"] / 1e3
    else:
        z1, z0 = complex(d["r"], d["x"]), complex(d["r0"], d["x0"])
        b, rate = d.get("b", 0.0), d.get("rate", 0.0)
    return Branch(d["name"], d["f"], d["t"], z1, z0, b, rate=rate)


def _transformer(d, base):
    # "mva" present: impedance is on the transformer's own rating
    k = base / d["mva"] if "mva" in d else 1.0
    z1 = complex(d["r"], d["x"]) * k
    z0 = complex(d.get("r0", d["r"]), d.get("x0", d["x"])) * k
    return Branch(d["name"], d["f"], d["t"], z1, z0, tap=d.get("tap", 1.0),
                  shift=d.get("shift", 0.0), conn=d["conn"], zn=complex(*d.get("zn", (0, 0))) * k,
                  rate=d.get("rate", d.get("mva", 0.0)))


def _gen(d, base):
    d = dict(d)
    if "sc_mva" in d:     # grid equivalent given by its fault levels
        s3, s1, xr = d.pop("sc_mva"), d.pop("sc_mva_1ph"), d.pop("x_over_r")
        unit = complex(1, xr) / abs(complex(1, xr))
        d["z1"] = d["z2"] = unit * base / s3
        d["z0"] = unit * (3 * base / s1 - 2 * base / s3)
    else:
        for k in ("z1", "z2", "z0"):
            d[k] = complex(*d[k])
    return Gen(**d)


def load(name):
    """Load a bundled case by name ("ieee14", "ieee30", "feeder") or any JSON file by path."""
    path = DATA / f"{name}.json"
    d = json.loads((path if path.exists() else Path(name)).read_text())
    base = d["base_mva"]
    buses = [Bus(**{**b, "xy": tuple(b.get("xy", (0, 0)))}) for b in d["buses"]]
    kv = {b.id: b.kv for b in buses}
    branches = [_line(x, base, kv[x["f"]]) for x in d["lines"]]
    branches += [_transformer(x, base) for x in d["transformers"]]
    return Network(d["name"], base, buses, branches, [_gen(g, base) for g in d["generators"]],
                   d.get("notes", ""), d.get("relays", []), d.get("study", {}))
