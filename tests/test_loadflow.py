import copy
import json
import warnings
from functools import cache

import numpy as np
import pandapower as pp
import pandapower.networks as nw
import pytest

from gridfault import load, solve
from gridfault.contingency import load_margin, rank, screen
from gridfault.loadflow import NotConverged, jacobian
from gridfault.network import DATA
from gridfault.ybus import ybus

warnings.filterwarnings("ignore")


def published(name):
    d = json.loads((DATA / f"{name}.json").read_text())["published_vm_va"]
    return np.array(list(d.values())).T


@cache
def panda_case(name):
    net = {"ieee14": nw.case14, "ieee30": nw.case_ieee30}[name]()
    if name == "ieee30":
        # the shipped copy has the reactive limits with the wrong sign compared with the archive
        net.gen["max_q_mvar"], net.gen["min_q_mvar"] = -net.gen.min_q_mvar, -net.gen.max_q_mvar
    return net


def panda(name):
    return copy.deepcopy(panda_case(name))


def cut(net, f, t):
    """Take a branch out of a pandapower net by bus numbers starting at 1."""
    for tab, a, b in ((net.line, "from_bus", "to_bus"), (net.trafo, "hv_bus", "lv_bus")):
        hit = tab[a].isin([f - 1, t - 1]) & tab[b].isin([f - 1, t - 1])
        if hit.any():
            tab.loc[hit, "in_service"] = False
            return
    raise KeyError((f, t))


@pytest.mark.parametrize("method", ["nr", "fdlf"])
def test_ieee14_against_published(method):
    vm, va = published("ieee14")
    r = solve(load("ieee14"), method)
    assert np.abs(r.vm - vm).max() < 0.0015      # the archive prints three decimals
    assert np.abs(r.va - va).max() < 0.02
    assert abs(r.S[0].real * 100 - 232.4) < 0.05


@pytest.mark.parametrize("method", ["nr", "fdlf"])
def test_ieee30_against_published(method):
    vm, va = published("ieee30")
    r = solve(load("ieee30"), method)
    assert np.abs(r.vm - vm).max() < 0.0007
    assert np.abs(r.va - va).max() < 0.45        # see the next test
    # Bus 2 wants 1.045 but the published answer is 1.043 with 50 Mvar, its limit.
    assert r.q_limited == {2: "max"}
    assert r.vm[1] == pytest.approx(1.043, abs=5e-4)


def test_ieee30_angle_gap_comes_from_line_1_3():
    """The archive gives x = 0.1652 for line 1-3, but its own published angles fit 0.1852, so one of
    the two is probably a typo. The bundled case keeps the archive value."""
    net = load("ieee30")
    assert net.branch("L1-3").z1 == 0.0452 + 0.1652j
    net.branch("L1-3").z1 = 0.0452 + 0.1852j
    assert np.abs(solve(net).va - published("ieee30")[1]).max() < 0.06


@pytest.mark.parametrize("name", ["ieee14", "ieee30"])
@pytest.mark.parametrize("limits", [True, False])
def test_against_pandapower(name, limits):
    p = panda(name)
    pp.runpp(p, enforce_q_lims=limits, tolerance_mva=1e-8, numba=False)
    r = solve(load(name), q_limits=limits)
    np.testing.assert_allclose(r.vm, p.res_bus.vm_pu, atol=1e-6)
    np.testing.assert_allclose(r.va, p.res_bus.va_degree, atol=1e-4)
    assert r.losses == pytest.approx(p.res_line.pl_mw.sum() + p.res_trafo.pl_mw.sum(), abs=1e-4)


@pytest.mark.parametrize("name", ["ieee14", "ieee30"])
def test_every_outage_against_pandapower(name):
    net, solved, islands = load(name), 0, 0
    for o, br in zip(screen(net), net.branches):
        p = panda(name)
        cut(p, br.f, br.t)
        try:
            pp.runpp(p, enforce_q_lims=True, max_iteration=30, numba=False)
        except pp.LoadflowNotConverged:
            assert not o.converged
            continue
        assert o.converged
        assert o.min_v == pytest.approx(p.res_bus.vm_pu.min(), abs=1e-5), o.branch
        assert set(o.lost_buses) == set(p.res_bus.index[p.res_bus.vm_pu.isna()] + 1)
        solved, islands = solved + 1, islands + bool(o.lost_buses)
    assert solved == len(net.branches) - 1       # only line 1-2 has no solution


def test_line_1_2_outage_is_caused_by_reactive_limits():
    net = load("ieee14")
    net.branch("L1-2").on = False
    with pytest.raises(NotConverged):
        solve(net)
    assert solve(net, q_limits=False).vm.min() > 0.99
    assert 0.9 < load_margin(load("ieee14"), "L1-2") < 1.0


def test_ranking_puts_worst_first():
    outs = screen(load("ieee30"))
    a = rank(outs, "overload")
    assert not a[0].converged
    idx = [o.overload_index for o in a[1:]]
    assert idx == sorted(idx, reverse=True)
    assert rank(outs, "voltage")[1].branch == "T28-27"


def test_jacobian_against_finite_differences():
    net = load("ieee14")
    Y, V = ybus(net), solve(net).V * np.exp(0.02j * np.arange(14))
    pq = np.array([3, 4, 6, 8, 9, 10, 11, 12, 13])
    pvpq = np.r_[[1, 2, 5, 7], pq]
    J = jacobian(Y, V, pvpq, pq).toarray()

    def f(x):
        va, vm = np.angle(V), np.abs(V)
        va[pvpq] += x[:len(pvpq)]
        vm[pq] += x[len(pvpq):]
        v = vm * np.exp(1j * va)
        s = v * (Y @ v).conj()
        return np.r_[s[pvpq].real, s[pq].imag]

    h = 1e-6
    num = np.array([(f(h * e) - f(-h * e)) / (2 * h) for e in np.eye(J.shape[1])]).T
    np.testing.assert_allclose(J, num, atol=1e-7)


@pytest.mark.parametrize("name", ["ieee14", "ieee30", "feeder"])
def test_methods_agree_and_power_balances(name):
    net = load(name)
    a, b = solve(net), solve(net, "fdlf")
    np.testing.assert_allclose(a.V, b.V, atol=1e-6)
    shunt = sum(x.gs * v ** 2 for x, v in zip(net.buses, a.vm))
    assert a.S.sum().real * net.base == pytest.approx(a.losses + shunt, abs=1e-5)


def test_newton_converges_quadratically():
    h = solve(load("ieee14"), q_limits=False).history
    assert h[3] < h[2] ** 2


def test_disconnected_bus_is_an_error():
    net = load("ieee14")
    net.branch("T7-8").on = False
    with pytest.raises(ValueError, match="not connected"):
        solve(net)
