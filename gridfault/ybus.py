"""Branch two-port admittances and the bus admittance matrix, for each sequence network."""
import numpy as np
import scipy.sparse as sp

POS, NEG, ZERO = 1, 2, 0


def two_port(br, seq=POS, charging=True, taps=True):
    """Return yff, yft, ytf, ytt so that [If, It] = y [Vf, Vt], currents flowing into the branch.

    The transformer model is an ideal ratio a = tap * exp(j shift) on the from side, then the
    leakage impedance. Negative sequence sees the opposite phase shift. In zero sequence the
    winding connection decides whether there is a path at all.
    """
    tap = br.tap if taps else 1.0
    if seq == ZERO and not br.is_line:
        gf, gt = br.grounded_sides
        df, dt = br.delta_sides
        y = 1 / (br.z0 + 3 * br.zn)
        if gf and gt:
            return y / tap ** 2, -y / tap, -y / tap, y
        if gf and dt:                      # current circulates in the delta: shunt on the YN side
            return y / tap ** 2, 0, 0, 0
        if gt and df:
            return 0, 0, 0, y
        return 0, 0, 0, 0
    if seq == ZERO:
        y = 1 / br.z0
        return y, -y, -y, y
    y = 1 / br.z1
    half = 0.5j * br.b if charging else 0
    a = tap * np.exp(1j * np.radians(br.shift if seq == POS else -br.shift))
    return (y + half) / tap ** 2, -y / np.conj(a), -y / a, y + half


def ybus(net, seq=POS, charging=True, shunts=True, sources=False, taps=True):
    """Sparse bus admittance matrix. sources=True adds generator impedances to ground."""
    rows, cols, vals = [], [], []

    def add(i, j, y):
        rows.append(i), cols.append(j), vals.append(y)

    for br in net.branches:
        if not br.on:
            continue
        i, j = net.idx[br.f], net.idx[br.t]
        yff, yft, ytf, ytt = two_port(br, seq, charging, taps)
        add(i, i, yff), add(i, j, yft), add(j, i, ytf), add(j, j, ytt)
    if shunts:
        for i, b in enumerate(net.buses):
            add(i, i, complex(b.gs, b.bs) / net.base)
    if sources:
        for g in net.gens:
            if seq != ZERO or g.grounded:
                z = {POS: g.z1, NEG: g.z2, ZERO: g.z0}[seq]
                add(net.idx[g.bus], net.idx[g.bus], 1 / z)
    return sp.csc_matrix((np.array(vals, complex), (rows, cols)), shape=(net.n, net.n))


def branch_currents(net, V, seq=POS, charging=True, taps=True):
    """Per unit current into each branch at its from end and its to end."""
    out = np.zeros((len(net.branches), 2), complex)
    for k, br in enumerate(net.branches):
        if br.on:
            vf, vt = V[net.idx[br.f]], V[net.idx[br.t]]
            yff, yft, ytf, ytt = two_port(br, seq, charging, taps)
            out[k] = yff * vf + yft * vt, ytf * vf + ytt * vt
    return out
