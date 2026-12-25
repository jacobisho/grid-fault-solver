"""Short circuits by symmetrical components.

Loads and line charging are left out, which is the usual hand-calculation assumption. Generators
are a voltage behind an impedance. Phase a is the odd one out: line to ground is a-g, line to
line is b-c, double line to ground is b-c-g.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import splu

from .loadflow import solve
from .ybus import NEG, POS, ZERO, branch_currents, ybus

KINDS = ("3ph", "lg", "ll", "llg")
_a = np.exp(2j * np.pi / 3)
A = np.array([[1, 1, 1], [1, _a ** 2, _a], [1, _a, _a ** 2]])   # abc = A @ (zero, pos, neg)


@dataclass
class Fault:
    bus: int
    kind: str
    z: tuple                 # Thevenin Z1, Z2, Z0 at the bus, pu
    i012: np.ndarray         # sequence currents into the fault, pu
    v012: np.ndarray         # (3, n) sequence voltages at every bus, pu
    b012: np.ndarray         # (branches, 2 ends, 3) sequence currents into each branch, pu
    ibase: float             # amps at the faulted bus

    @property
    def amps(self):
        """Fault current magnitude in each phase, amps."""
        return np.abs(A @ self.i012) * self.ibase

    @property
    def worst(self):
        return self.amps.max()

    @property
    def ground_amps(self):
        return 3 * abs(self.i012[0]) * self.ibase

    @property
    def vabc(self):
        return np.abs(A @ self.v012).T        # (n, 3)

    def branch_abc(self, k, end=0):
        return A @ self.b012[k, end]


class FaultStudy:
    """Factor the three sequence networks once, then place faults anywhere.

    prefault: "flat" is 1.0 pu everywhere with taps at nominal. "loadflow" uses the solved case.
    inject: {bus id: complex pu current}, positive sequence, for inverters that act as a current
    source during the fault.
    """

    def __init__(self, net, prefault="flat", inject=None):
        self.net = net
        self.taps = prefault != "flat"
        opts = dict(charging=False, shunts=False, sources=True, taps=self.taps)
        self.lu1 = splu(ybus(net, POS, **opts))
        self.lu2 = splu(ybus(net, NEG, **opts))

        Y0 = ybus(net, ZERO, **opts)
        self.floating = self._ungrounded_islands()
        if self.floating:
            # These parts have no zero sequence path to ground, so Y0 is singular there. No zero
            # sequence current is ever injected into them. The 1 only makes the matrix solvable.
            Y0 = Y0.tolil()
            for island in self.floating:
                Y0[min(island), min(island)] += 1
            Y0 = Y0.tocsc()
        self.lu0 = splu(Y0)

        if prefault == "flat":
            lag = net.angles_from_slack()
            self.V = np.exp(-1j * np.radians([lag[b.id] for b in net.buses]))
        else:
            self.V = solve(net).V
        if inject:
            i = np.zeros(net.n, complex)
            for b, val in inject.items():
                i[net.idx[b]] = val
            self.V = self.V + self.lu1.solve(i)

    def _ungrounded_islands(self):
        net = self.net
        parent = list(range(net.n))

        def root(i):
            while parent[i] != i:
                i = parent[i]
            return i

        earthed = {net.idx[g.bus] for g in net.gens if g.grounded}
        for br in net.branches:
            if not br.on:
                continue
            i, j = net.idx[br.f], net.idx[br.t]
            gf, gt = br.grounded_sides
            df, dt = br.delta_sides
            if br.is_line or (gf and gt):
                parent[root(i)] = root(j)
            elif gf and dt:
                earthed.add(i)
            elif gt and df:
                earthed.add(j)
        ok = {root(i) for i in earthed}
        islands = {}
        for i in range(net.n):
            if root(i) not in ok:
                islands.setdefault(root(i), set()).add(i)
        return list(islands.values())

    def run(self, bus, kind, zf=0j):
        """zf in pu. It sits between the phases for "ll", from each phase to the common point for
        "3ph", and from the faulted point to ground for "lg" and "llg"."""
        net, k = self.net, self.net.idx[bus]
        e = np.zeros(net.n, complex)
        e[k] = 1
        c1, c2, c0 = self.lu1.solve(e), self.lu2.solve(e), self.lu0.solve(e)
        E, z1, z2, z0 = self.V[k], c1[k], c2[k], c0[k]
        island = next((s for s in self.floating if k in s), None)
        if island:
            z0 = np.inf

        i0 = 0j
        if kind == "3ph":
            i1, i2 = E / (z1 + zf), 0j
        elif kind == "ll":
            i1 = E / (z1 + z2 + zf)
            i2 = -i1
        elif kind == "lg":
            i1 = 0j if island else E / (z1 + z2 + z0 + 3 * zf)
            i2 = i0 = i1
        elif kind == "llg":
            if island:
                i1 = E / (z1 + z2)
                i2 = -i1
            else:
                zg = z0 + 3 * zf
                i1 = E / (z1 + z2 * zg / (z2 + zg))
                i2, i0 = -i1 * zg / (z2 + zg), -i1 * z2 / (z2 + zg)
        else:
            raise ValueError(f"fault kind must be one of {KINDS}")

        v1, v2, v0 = self.V - c1 * i1, -c2 * i2, -c0 * i0
        if island and kind in ("lg", "llg"):
            # The whole island shifts together so that the faulted phase sits at ground.
            v0 = np.zeros(net.n, complex)
            v0[list(island)] = -(v1[k] + v2[k]) if kind == "lg" else v1[k]

        b = [branch_currents(net, v, s, charging=False, taps=self.taps)
             for v, s in ((v0, ZERO), (v1, POS), (v2, NEG))]
        return Fault(bus, kind, (z1, z2, z0), np.array([i0, i1, i2]), np.array([v0, v1, v2]),
                     np.stack(b, axis=2), net.ibase(bus))
