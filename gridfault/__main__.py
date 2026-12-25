"""Command line: python -m gridfault <command> [case]"""
import argparse
from pathlib import Path

from . import contingency, hosting, relays
from .faults import KINDS, FaultStudy
from .loadflow import solve
from .network import load


def cmd_flow(a):
    net = load(a.case)
    r = solve(net, a.method, q_limits=not a.no_q_limits)
    print(f"{net.name}: solved in {r.iterations} iterations, losses {r.losses:.2f} MW")
    print(f"{'bus':>4} {'V pu':>7} {'angle':>8} {'load MW':>8} {'load Mvar':>9}")
    for b, v, ang in zip(net.buses, r.vm, r.va):
        print(f"{b.id:>4} {v:7.4f} {ang:8.3f} {b.pd:8.2f} {b.qd:9.2f}")
    for b, q in r.gen_q().items():
        print(f"generator at bus {b}: {q:.2f} Mvar"
              + (f"  held at its {r.q_limited[b]} limit" if b in r.q_limited else ""))
    print(f"{'branch':>8} {'MW':>8} {'Mvar':>8} {'loading':>8}")
    for br, s, l in zip(net.branches, r.flows[:, 0], r.loading):
        print(f"{br.name:>8} {s.real:8.2f} {s.imag:8.2f} {100 * l:7.1f}%")


def cmd_fault(a):
    net = load(a.case)
    st = FaultStudy(net, a.prefault)
    print(f"{net.name}, prefault {a.prefault}. Phase amps at the fault (a, b, c) and 3I0.")
    for b in [a.bus] if a.bus else list(net.idx):
        zf = a.zf / (net.bus(b).kv ** 2 / net.base)
        for kind in [a.type] if a.type else KINDS:
            f = st.run(b, kind, zf)
            print(f"bus {b:>3} {kind:>4}  " + " ".join(f"{x:9.0f}" for x in f.amps)
                  + f"   3I0 {f.ground_amps:8.0f}")
            if a.bus and a.type:
                print("voltages during the fault, pu (a, b, c)")
                for bb, v in zip(net.buses, f.vabc):
                    print(f"  bus {bb.id:>3}  " + "  ".join(f"{x:.3f}" for x in v))


def cmd_n1(a):
    net = load(a.case)
    outs = contingency.screen(net)
    for by in ("overload", "voltage"):
        print(f"\n{net.name}, worst outages by {by}")
        for o in contingency.rank(outs, by)[:a.top]:
            if not o.converged:
                m = contingency.load_margin(net, o.branch)
                print(f"{o.branch:>8}  no solution at full load, solves up to {m:.0%} of load")
                continue
            what = [f"{n} {100 * l:.0f}%" for n, l in o.overloads] if by == "overload" else \
                   [f"bus {b} {v:.3f}" for b, v in o.voltages]
            cut = f"  cuts off buses {o.lost_buses} ({o.lost_mw:.1f} MW)" if o.lost_buses else ""
            print(f"{o.branch:>8}  max loading {100 * o.max_loading:4.0f}%  min V {o.min_v:.3f}  "
                  + (", ".join(what) or "nothing outside limits") + cut)


def cmd_relays(a):
    net = load(a.case)
    st = FaultStudy(net)
    rs = relays.coordinate(net, a.curve, st)
    print(f"{net.name}, curve {a.curve}\nrelay  on      phase A   TMS  ground A   TMS")
    for r in rs.values():
        print(f"{r.name:>5}  {net.branches[r.branch].name:<6} {r.pickup:8d} {r.tms:5.2f} "
              f"{r.ground_pickup:9d} {r.ground_tms:5.2f}")
    checks = relays.audit(net, rs, st)
    print("\nsmallest margin for each pair")
    for pair in dict.fromkeys((c.primary, c.backup) for c in checks):
        c = min((c for c in checks if (c.primary, c.backup) == pair), key=lambda c: c.margin)
        print(f"{c.primary} then {c.backup}: {c.margin:.3f} s ({c.kind} at bus {c.bus}, "
              f"{c.t_primary:.3f} s and {c.t_backup:.3f} s)")
    print("\nsmallest phase fault over pickup: own zone, backup zone")
    for n, (own, back) in relays.reach(net, rs, st).items():
        print(f"{n}: {own:.1f}" + (f", {back:.1f}" if back else ""))


def cmd_hosting(a):
    net = load(a.case)
    mws, out = hosting.study(net)
    print(f"{net.name}: last solar size (MW) that passes each check, load at "
          f"{net.extra['light_load']:.0%} of peak")
    for name, d in out.items():
        print(f"\n{name}")
        for k, v in d["limits"].items():
            print(f"  {k:<38}" + (f"over {mws[-1]:g}" if v is None else f"{v:g}"))
    print("\nstation set point, lowest voltage at peak, voltage limit in MW (unity pf, 0.95 pf)")
    for sp, vmin, *lim in hosting.set_point_effect(net):
        print(f"  {sp:.2f}  {vmin:.3f}  " + "  ".join("over 30" if v is None else f"{v:g}" for v in lim))


def cmd_plot(a):
    from . import plots
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    for c in ("ieee14", "ieee30", "feeder"):
        plots.single_line(load(c), out / f"{c}.png")
    plots.time_current(load("feeder"), out / "relays.png")
    plots.hosting_curves(load("feeder"), out / "hosting.png")
    print(f"plots written to {out}/")


def main():
    p = argparse.ArgumentParser(prog="gridfault", description="Load flow, faults, N-1 and relays")
    sub = p.add_subparsers(required=True)

    def add(name, fn, case, help):
        s = sub.add_parser(name, help=help)
        s.set_defaults(fn=fn)
        s.add_argument("case", nargs="?", default=case, help="ieee14, ieee30, feeder or a JSON file")
        return s

    s = add("flow", cmd_flow, "ieee14", "solve the load flow")
    s.add_argument("--method", choices=("nr", "fdlf"), default="nr")
    s.add_argument("--no-q-limits", action="store_true")
    s = add("fault", cmd_fault, "ieee14", "short circuit currents")
    s.add_argument("--bus", type=int)
    s.add_argument("--type", choices=KINDS)
    s.add_argument("--zf", type=float, default=0.0, help="fault resistance, ohms")
    s.add_argument("--prefault", choices=("flat", "loadflow"), default="flat")
    s = add("n1", cmd_n1, "ieee14", "lose each branch in turn")
    s.add_argument("--top", type=int, default=6)
    s = add("relays", cmd_relays, "feeder", "relay settings and margin check")
    s.add_argument("--curve", choices=relays.CURVES, default="VI")
    add("hosting", cmd_hosting, "feeder", "how much solar fits on the feeder")
    s = sub.add_parser("plot", help="write all plots")
    s.set_defaults(fn=cmd_plot)
    s.add_argument("--out", default="images")
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
