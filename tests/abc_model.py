"""Second fault solver used only to check the first one. It never uses sequence networks to solve:
every bus has nodes a, b, c, transformers are three windings wired in wye or delta, and the fault
is wired in as conductors. The matrix is solved directly."""
import numpy as np

a = np.exp(2j * np.pi / 3)
A = np.array([[1, 1, 1], [1, a * a, a], [1, a, a * a]])
AI = np.linalg.inv(A)
EYE = np.eye(3)
ROLL = np.roll(EYE, 1, axis=0)      # row a picks c, row b picks a, row c picks b


def phases(y0, y1, y2=None):
    return A @ np.diag([y0, y1, y1 if y2 is None else y2]) @ AI


def solve_abc(net, bus, kind, zf=1e-6, inject=None):
    n = net.n
    neutrals = 2 * len(net.branches)
    Y = np.zeros((3 * n + neutrals,) * 2, complex)
    I = np.zeros(len(Y), complex)
    at = lambda i: list(range(3 * i, 3 * i + 3))
    # Tiny stray capacitance to ground, because floating parts have no fixed voltage otherwise.
    # Much smaller on neutrals, so an ungrounded neutral is free to move.
    Y[np.diag_indices(len(Y))] = np.r_[np.full(3 * n, 1e-5j), np.full(neutrals, 1e-9j)]

    for k, br in enumerate(net.branches):
        f, t = at(net.idx[br.f]), at(net.idx[br.t])
        if br.is_line:
            y = phases(1 / br.z0, 1 / br.z1)
            for p, q, s in ((f, f, 1), (t, t, 1), (f, t, -1), (t, f, -1)):
                Y[np.ix_(p, q)] += s * y
            continue
        # winding voltage = N @ (node voltages), one row per leg
        cols, blocks = [], []
        from_w, to_w = br.conn.rstrip("ynd"), br.conn.lstrip("YND")
        for side, (nodes, w) in enumerate(((f, from_w), (t, to_w))):
            sign = 1 if side == 0 else -1
            if w.upper() == "D":
                # For a lag of 30 degrees a delta on the from side uses a-c, and a delta only on the
                # to side uses a-b. Delta to delta is wired the same way on both sides.
                N = (EYE - ROLL if br.conn[0] == "D" else EYE - ROLL.T) / np.sqrt(3)
                cols += nodes
                blocks.append(sign * N)
            elif w.upper() == "YN" and not br.zn:
                cols += nodes
                blocks.append(sign * EYE)
            else:
                m = 3 * n + 2 * k + side
                cols += nodes + [m]
                blocks.append(sign * np.hstack([EYE, -np.ones((3, 1))]))
                if w.upper() == "YN":
                    # zn is the total, so split it when both sides are grounded
                    Y[m, m] += (2 if br.conn == "YNyn" else 1) / br.zn
        N = np.hstack(blocks)
        Y[np.ix_(cols, cols)] += N.T @ phases(1 / br.z0, 1 / br.z1) @ N

    lag = net.angles_from_slack()
    for g in net.gens:
        p = at(net.idx[g.bus])
        y = phases(1 / g.z0 if g.grounded else 0, 1 / g.z1, 1 / g.z2)
        E = np.exp(-1j * np.radians(lag[g.bus])) * A[:, 1]
        Y[np.ix_(p, p)] += y
        I[p] += y @ E
    for b, i in (inject or {}).items():
        I[at(net.idx[b])] += i * A[:, 1]

    p = at(net.idx[bus])
    g = 1 / zf
    F = np.zeros((3, 3), complex)
    if kind == "3ph":
        F = g * (EYE - np.ones((3, 3)) / 3)
    elif kind == "lg":
        F[0, 0] = g
    elif kind == "ll":
        F[1:, 1:] = g * np.array([[1, -1], [-1, 1]])
    elif kind == "llg":
        F[1, 1] = F[2, 2] = g
    Y[np.ix_(p, p)] += F
    V = np.linalg.solve(Y, I)
    return V[:3 * n].reshape(n, 3), F @ V[p]
