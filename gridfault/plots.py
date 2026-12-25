import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import hosting
from .faults import FaultStudy
from .loadflow import solve
from .relays import coordinate, op_time, seen_by

COLORS = ["#1b6ca8", "#d1603d", "#3a7d44", "#7d5ba6"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def single_line(net, path, result=None):
    r = result or solve(net)
    xy = np.array([b.xy for b in net.buses], float)
    span = np.ptp(xy, axis=0)
    fig, ax = plt.subplots(figsize=(10, max(3.2, min(8, 10 * span[1] / span[0]))))
    ax.grid(False), ax.axis("off")
    gens = {g.bus for g in net.gens}
    bar = 0.045 * span[0]
    load = r.loading
    for k, br in enumerate(net.branches):
        if not br.on:
            continue
        a, b = xy[net.idx[br.f]], xy[net.idx[br.t]]
        heavy = load[k] > 1
        ax.plot(*zip(a, b), color="#c0392b" if heavy else "#8a8f98", zorder=1,
                lw=1 + 2.5 * min(np.nan_to_num(load[k]), 1.2))
        if not br.is_line:
            m, d = (a + b) / 2, (b - a) / np.linalg.norm(b - a) * 0.009 * span[0]
            for p in (m - d, m + d):
                ax.plot(*p, "o", ms=9, mfc="none", mec="#333", mew=1.2, zorder=2)
    cmap, norm = plt.get_cmap("viridis"), plt.Normalize(r.vm.min(), r.vm.max())
    for i, b in enumerate(net.buses):
        x, y = xy[i]
        ax.plot([x - bar / 2, x + bar / 2], [y, y], lw=6, color=cmap(norm(r.vm[i])),
                solid_capstyle="butt", zorder=3)
        tag = f"{b.name or b.id}" + (" (G)" if b.id in gens else "")
        ax.annotate(f"{tag}\n{r.vm[i]:.3f}, {r.va[i]:.1f}°", (x, y), (0, 6),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.5, zorder=4,
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.6))
    ax.margins(0.07, 0.14 if span[1] > 5 else 0.3)
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, label="voltage, pu", shrink=0.7, pad=0.01)
    ax.set_title(f"{net.name}: voltage (pu) and angle. Thicker line means closer to its rating.")
    _save(fig, path)


def time_current(net, path, curve="VI"):
    study, relays = FaultStudy(net), coordinate(net, curve)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    for ax, elem, title in ((axes[0], 0, "Phase elements"), (axes[1], 1, "Ground elements (3I0)")):
        for r, c in zip(relays.values(), COLORS):
            kind = "3ph" if elem == 0 else "lg"
            top = seen_by(net, r, study.run(net.branches[r.branch].f, kind))[elem]
            pick, tms = ((r.pickup, r.tms), (r.ground_pickup, r.ground_tms))[elem]
            i = np.geomspace(pick * 1.02, top, 400)
            ax.loglog(i, op_time(i, pick, tms, r.curve), color=c, lw=2,
                      label=f"{r.name}: {pick} A, TMS {tms:.2f}")
            ax.plot(top, op_time(top, pick, tms, r.curve), "o", color=c, ms=5)
        ax.set(xlabel="primary amps at 27.6 kV", title=title, ylim=(0.02, 100))
        ax.legend(frameon=False)
    axes[0].set_ylabel("operating time, s")
    fig.suptitle(f"Relay curves ({curve}). Each ends at the largest fault just past that relay.")
    _save(fig, path)


def hosting_curves(net, path, data=None):
    mws, out = data or hosting.study(net)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    for (name, d), c in zip(out.items(), COLORS):
        a.plot(mws, [p.vmax for p in d["points"]], color=c, lw=1.6, label=name)
    a.axhline(net.extra["vhigh"], color="#333", ls="--", lw=1)
    a.text(mws[-1], net.extra["vhigh"] + 0.001, "limit", fontsize=8, ha="right")
    a.set_ylim(1.01, 1.085)
    a.set(xlabel="solar on the feeder, MW", ylabel="highest 27.6 kV voltage, pu",
          title="Voltage at 25 % load")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    lim = out["end, unity pf"]["limits"]
    names = sorted(lim, key=lambda n: np.inf if lim[n] is None else lim[n], reverse=True)
    vals = [mws[-1] if lim[n] is None else lim[n] for n in names]
    b.barh(names, vals, color=[COLORS[0] if lim[n] is not None else "#c9ced6" for n in names])
    for k, n in enumerate(names):
        b.text(vals[k] + 0.4, k, f"{vals[k]:g}" if lim[n] is not None else f"over {mws[-1]:g}",
               va="center", fontsize=8)
    b.set(xlabel="last size that passes, MW", title="All solar at the far end, unity power factor",
          xlim=(0, mws[-1] * 1.15))
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, path)
