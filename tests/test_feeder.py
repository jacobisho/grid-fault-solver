from math import sqrt

import numpy as np
import pytest

from gridfault import FaultStudy, load, solve
from gridfault import hosting as h
from gridfault.relays import CTI, CURVES, audit, coordinate, op_time, reach, seen_by


def test_curves_at_ten_times_pickup():
    # worked by hand from t = k / (10 ** alpha - 1)
    assert op_time(1000, 100, 1, "SI") == pytest.approx(2.971, abs=1e-3)
    assert op_time(1000, 100, 1, "VI") == pytest.approx(1.5)
    assert op_time(1000, 100, 1, "EI") == pytest.approx(80 / 99)
    assert op_time(100, 100, 1, "SI") == np.inf


@pytest.mark.parametrize("curve", CURVES)
def test_relays_coordinate(curve):
    net = load("feeder")
    rs = coordinate(net, curve)
    checks = audit(net, rs)
    assert len(checks) == (4 + 3 + 2) * 4
    assert min(c.margin for c in checks) >= CTI - 1e-9
    assert all(np.isfinite(c.t_primary) for c in checks)


def test_margin_holds_between_buses():
    """Settings are chosen from faults at buses. Slide the current through every value between."""
    rs = coordinate(load("feeder"))
    for up in rs.values():
        for d in up.backs_up:
            i = np.geomspace(rs[d].pickup, 6000, 4000)
            i = i[i > up.pickup]      # below this the backup never trips
            gap = op_time(i, up.pickup, up.tms, "VI") - op_time(i, rs[d].pickup, rs[d].tms, "VI")
            top = seen_by(load("feeder"), rs[d], FaultStudy(load("feeder")).run(
                load("feeder").branches[rs[d].branch].f, "3ph"))[0]
            assert np.min(gap[i <= top]) >= CTI - 1e-9


def test_pickups_clear_load_and_see_faults():
    net = load("feeder")
    rs, r = coordinate(net), solve(net)
    for x in rs.values():
        br = net.branches[x.branch]
        amps = r.loading[x.branch] * br.rate * 1e3 / (sqrt(3) * net.bus(br.f).kv)
        assert x.pickup >= 1.5 * amps * 0.999
    assert all(own > 2 and (back or 9) > 1.5 for own, back in reach(net, rs).values())


def test_tap_changer_holds_station_voltage():
    net = load("feeder")
    for scale in (0.25, 1.0):
        r = h.regulate(h.with_solar(net, 0, {}, load_scale=scale))
        assert abs(r.vm[1] - 1.02) <= 0.00625


def test_voltage_rise_matches_the_hand_formula():
    """dV is about (P R - Q X) / V for solar at the far end, with R and X of the whole line."""
    net = load("feeder")
    r_pu, x_pu = 15 * 0.12 / (27.6 ** 2 / 100), 15 * 0.40 / (27.6 ** 2 / 100)
    for pf, q in ((1.0, 0.0), (0.95, 0.05 * 0.32868)):
        a, b = (solve(h.with_solar(net, mw, {7: 1.0}, pf, 0.25)) for mw in (0, 5))
        # rise along the line only, so the station bus change is taken out
        rise = (b.vm[6] - b.vm[1]) - (a.vm[6] - a.vm[1])
        assert rise == pytest.approx(0.05 * r_pu - q * x_pu, abs=0.0012)


def test_station_reverse_power_balance():
    p = h.operate(load("feeder"), 20, {7: 1.0})
    load_mw = 0.25 * sum(b.pd for b in load("feeder").buses)
    assert 0 < 20 - load_mw - p.reverse * 50 < 1.0       # the rest is losses


def test_solar_limits():
    net = load("feeder")
    rs = coordinate(net)
    i_18 = 1.2 * 18e3 / (sqrt(3) * 27.6)
    p = h.protection(net, rs, 18, {7: 1.0})
    assert p["backfeed"] == pytest.approx(i_18 / rs["R1"].pickup, rel=1e-6)
    assert h.protection(net, rs, 19, {7: 1.0})["backfeed"] > 1
    assert h.protection(net, rs, 40, {7: 1.0})["margin"] >= h.MIN_MARGIN


def test_lower_set_point_fits_more_solar():
    net = load("feeder")
    rows = h.set_point_effect(net, (1.04, 1.05), step=0.5, top=20)
    assert rows[0][2] > rows[1][2]
    assert rows[1][3] is None            # absorbing reactive power removes the voltage limit
