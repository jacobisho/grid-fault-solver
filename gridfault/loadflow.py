"""AC load flow: Newton-Raphson, and fast decoupled for comparison."""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .ybus import branch_currents, ybus


class NotConverged(RuntimeError):
    pass


@dataclass
class Result:
    net: object
    V: np.ndarray            # complex bus voltages, pu
    iterations: int
    history: list            # largest mismatch before each iteration, pu
    S: np.ndarray            # net injection at each bus, pu
    q_limited: dict          # bus id: "max" or "min"

    @property
    def vm(self):
        return np.abs(self.V)

    @property
    def va(self):
        return np.degrees(np.angle(self.V))

    @property
    def flows(self):
        """Complex MVA into each branch at the from and to ends."""
        net, I = self.net, branch_currents(self.net, self.V)
        f = np.array([net.idx[b.f] for b in net.branches], int)
        t = np.array([net.idx[b.t] for b in net.branches], int)
        return np.column_stack([self.V[f] * I[:, 0].conj(), self.V[t] * I[:, 1].conj()]) * net.base

    @property
    def loading(self):
        """Worst-end current over rated current, NaN where a branch has no rating."""
        I = np.abs(branch_currents(self.net, self.V)).max(axis=1) * self.net.base
        rate = np.array([b.rate or np.nan for b in self.net.branches])
        return I / rate

    @property
    def losses(self):
        return self.flows.sum().real

    def gen_q(self):
        """Mvar produced at each generator bus."""
        net = self.net
        return {b: self.S[net.idx[b]].imag * net.base + net.bus(b).qd
                for b in sorted({g.bus for g in net.gens})}


def jacobian(Y, V, pvpq, pq):
    """d(P, Q)/d(angle, magnitude), from differentiating S = V conj(Y V)."""
    I = Y @ V
    dV, dI, dU = sp.diags(V), sp.diags(I), sp.diags(V / np.abs(V))
    dS_da = 1j * dV @ (dI - Y @ dV).conj()
    dS_dm = dV @ (Y @ dU).conj() + dI.conj() @ dU
    dS_da, dS_dm = dS_da.tocsr(), dS_dm.tocsr()
    return sp.bmat([[dS_da[pvpq][:, pvpq].real, dS_dm[pvpq][:, pq].real],
                    [dS_da[pq][:, pvpq].imag, dS_dm[pq][:, pq].imag]], format="csc")


def _newton(net, Y, V, S, pv, pq, tol, max_iter):
    pvpq, hist = np.r_[pv, pq], []
    for it in range(max_iter + 1):
        d = S - V * (Y @ V).conj()
        mis = np.r_[d[pvpq].real, d[pq].imag]
        hist.append(np.abs(mis).max(initial=0))
        if hist[-1] < tol:
            return V, it, hist
        if not np.isfinite(hist[-1]) or hist[-1] > 1e6:
            break
        dx = splu(jacobian(Y, V, pvpq, pq)).solve(mis)
        va, vm = np.angle(V), np.abs(V)
        va[pvpq] += dx[:len(pvpq)]
        vm[pq] += dx[len(pvpq):]
        V = vm * np.exp(1j * va)
    raise NotConverged(f"{net.name}: Newton-Raphson stopped at mismatch {hist[-1]:.2e} pu")


def _decoupled(net, Y, V, S, pv, pq, tol, max_iter):
    """Fast decoupled, XB version. B' uses 1/x only. B'' is -Im(Y) with phase shifts removed.
    Both are factored once and reused. One iteration is an angle step and a voltage step."""
    pvpq, hist = np.r_[pv, pq], []
    b1, b2 = net.copy(), net.copy()
    for br in b1.branches:
        br.z1, br.shift = 1j * br.z1.imag, 0.0
    for br in b2.branches:
        br.shift = 0.0
    B1 = -ybus(b1, charging=False, shunts=False, taps=False).imag.tocsr()[pvpq][:, pvpq]
    B2 = -ybus(b2).imag.tocsr()[pq][:, pq]
    lu1, lu2 = splu(B1.tocsc()), splu(B2.tocsc()) if len(pq) else None
    va, vm = np.angle(V), np.abs(V)
    for it in range(max_iter + 1):
        V = vm * np.exp(1j * va)
        d = S - V * (Y @ V).conj()
        hist.append(max(np.abs(d[pvpq].real).max(initial=0), np.abs(d[pq].imag).max(initial=0)))
        if hist[-1] < tol:
            return V, it, hist
        if not np.isfinite(hist[-1]) or hist[-1] > 1e6:
            break
        va[pvpq] += lu1.solve(d[pvpq].real / vm[pvpq])
        V = vm * np.exp(1j * va)
        d = S - V * (Y @ V).conj()
        if len(pq):
            vm[pq] += lu2.solve(d[pq].imag / vm[pq])
    raise NotConverged(f"{net.name}: fast decoupled stopped at mismatch {hist[-1]:.2e} pu")


def solve(net, method="nr", q_limits=True, tol=1e-8, max_iter=None):
    """Solve the load flow. When a generator runs out of reactive power its bus stops holding
    voltage: it is fixed at the limit and solved as a load bus. It goes back to holding voltage
    if the voltage shows it no longer needs the limit."""
    inner = {"nr": _newton, "fdlf": _decoupled}[method]
    max_iter = max_iter or {"nr": 20, "fdlf": 200}[method]
    Y, n, base = ybus(net), net.n, net.base

    S = -np.array([complex(b.pd, b.qd) for b in net.buses]) / base
    qd = np.array([b.qd for b in net.buses]) / base
    qmin, qmax, vset = np.zeros(n), np.zeros(n), np.ones(n)
    is_gen = np.zeros(n, bool)
    for g in net.gens:
        i = net.idx[g.bus]
        S[i] += g.p / base
        qmin[i] += g.qmin / base
        qmax[i] += g.qmax / base
        vset[i], is_gen[i] = g.v, True
    slack = net.slack
    is_gen[slack] = False

    lag = net.angles_from_slack()
    if len(lag) < n:
        raise ValueError(f"buses not connected to the slack: {sorted(set(net.idx) - set(lag))}")
    V = vset * np.exp(-1j * np.radians([lag[b.id] for b in net.buses]))

    fixed, total, history = {}, 0, []
    for _ in range(30):
        pv = np.array([i for i in range(n) if is_gen[i] and i not in fixed], int)
        pq = np.array([i for i in range(n) if i != slack and i not in set(pv)], int)
        V, its, hist = inner(net, Y, V, S, pv, pq, tol, max_iter)
        total += its
        history += hist
        if not q_limits:
            break
        qg = (V * (Y @ V).conj()).imag + qd
        changed = False
        for i in pv:
            if qg[i] > qmax[i] + 1e-6 or qg[i] < qmin[i] - 1e-6:
                fixed[i] = "max" if qg[i] > qmax[i] else "min"
                lim = qmax[i] if fixed[i] == "max" else qmin[i]
                S[i] = S[i].real + 1j * (lim - qd[i])
                changed = True
        if not changed:
            for i, side in list(fixed.items()):
                v = abs(V[i])
                if (side == "max" and v > vset[i] + 1e-6) or (side == "min" and v < vset[i] - 1e-6):
                    del fixed[i]
                    V[i] *= vset[i] / v
                    changed = True
        if not changed:
            break
    else:
        raise NotConverged(f"{net.name}: generators kept switching between limits")
    return Result(net, V, total, history, V * (Y @ V).conj(),
                  {net.buses[i].id: s for i, s in fixed.items()})
