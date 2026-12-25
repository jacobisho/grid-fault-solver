import warnings
from math import sqrt

import numpy as np
import pandapower as pp
import pandapower.shortcircuit as sc
import pytest
from abc_model import solve_abc

from gridfault import FaultStudy, load
from gridfault.faults import KINDS, A
from gridfault.network import CONNECTIONS, Branch, Bus, Gen, Network

warnings.filterwarnings("ignore")


def chain(c1, c2, zn=0j):
    """Source, transformer, line, transformer, line."""
    def lag(c):
        return 30.0 if c.startswith("D") != c.endswith("d") else 0.0
    tr = lambda name, f, t, c, x: Branch(name, f, t, 0.01 + 1j * x, 0.012 + 0.9j * x, shift=lag(c),
                                         conn=c, zn=zn if "N" in c or "yn" in c else 0j)
    line = lambda name, f, t: Branch(name, f, t, 0.03 + 0.1j, 0.09 + 0.33j)
    return Network("chain", 100, [Bus(i, 10) for i in range(1, 6)],
                   [tr("T1", 1, 2, c1, 0.1), line("L1", 2, 3), tr("T2", 3, 4, c2, 0.15),
                    line("L2", 4, 5)],
                   [Gen(1, slack=True, z1=0.01 + 0.1j, z2=0.01 + 0.12j, z0=0.05j)])


def compare(net, tol=3e-4, inject=None, buses=None):
    st = FaultStudy(net, inject=inject)
    for b in buses or net.idx:
        for kind in KINDS:
            f = st.run(b, kind)
            V, I = solve_abc(net, b, kind, inject=inject)
            np.testing.assert_allclose(f.i012 @ A.T, I, atol=tol * 10, rtol=1e-4,
                                       err_msg=f"I {b} {kind}")
            np.testing.assert_allclose((A @ f.v012).T, V, atol=tol, err_msg=f"V {b} {kind}")


@pytest.mark.parametrize("c1", sorted(CONNECTIONS))
def test_all_winding_pairs_against_phase_model(c1):
    for c2 in sorted(CONNECTIONS):
        compare(chain(c1, c2))


def test_neutral_impedance_against_phase_model():
    compare(chain("Dyn", "YNyn", zn=0.05 + 0.02j))
    compare(chain("YNd", "Dyn", zn=0.3j))


def test_feeder_and_ieee14_against_phase_model():
    compare(load("feeder"))
    net = load("ieee14")
    for br in net.branches:          # the flat study puts taps at nominal
        br.tap = 1.0
    net.branch("T7-8").shift = 30.0  # the phase model has a real delta, so the shift is real too
    compare(net, buses=[4, 7, 8, 9, 14])


def test_inverter_injection_against_phase_model():
    compare(load("feeder"), inject={7: 0.2 * np.exp(-1.9j), 4: 0.05j})


def panda_feeder():
    src = load("feeder")
    n = pp.create_empty_network(f_hz=60, sn_mva=1)
    for b in src.buses:
        pp.create_bus(n, b.kv, index=b.id)
    g = src.gens[0]
    pp.create_ext_grid(n, 1, s_sc_max_mva=5000, s_sc_min_mva=5000, rx_max=1 / 15, rx_min=1 / 15,
                       x0x_max=g.z0.imag / g.z1.imag, x0x_min=g.z0.imag / g.z1.imag,
                       r0x0_max=1 / 15, r0x0_min=1 / 15)
    for br in src.branches:
        zb = src.bus(br.f).kv ** 2 / src.base
        if br.is_line:
            pp.create_line_from_parameters(
                n, br.f, br.t, 1, br.z1.real * zb, br.z1.imag * zb, 0, 1,
                r0_ohm_per_km=br.z0.real * zb, x0_ohm_per_km=br.z0.imag * zb, c0_nf_per_km=0,
                endtemp_degree=20)
        else:
            z = br.z1 * br.rate / src.base * 100
            pp.create_transformer_from_parameters(
                n, br.f, br.t, br.rate, src.bus(br.f).kv, src.bus(br.t).kv, z.real, abs(z), 0, 0,
                shift_degree=30, vector_group="Dyn", vk0_percent=abs(z), vkr0_percent=z.real,
                mag0_percent=1e6, mag0_rx=0, si0_hv_partial=0.5)
    return src, n


@pytest.mark.parametrize("kind,theirs", [("3ph", "3ph"), ("ll", "2ph"), ("lg", "1ph")])
def test_feeder_against_pandapower(kind, theirs):
    """The IEC 60909 minimum case uses a voltage factor of 1.0 above 1 kV and no transformer
    correction, so it should equal a plain 1.0 pu calculation."""
    src, n = panda_feeder()
    sc.calc_sc(n, fault=theirs, case="min")
    st = FaultStudy(src)
    for b in range(1, 10):
        assert st.run(b, kind).worst / 1e3 == pytest.approx(n.res_bus_sc.ikss_ka[b], rel=1e-3), b


def test_hand_calculation_at_the_station_bus():
    """Worked in ohms at 27.6 kV with no per unit, as you would on paper."""
    u = 27.6e3
    unit = complex(1, 15) / abs(complex(1, 15))
    grid = u ** 2 / 5000e6 * unit
    tx = (0.005 + 0.15j) * u ** 2 / 50e6
    z1, z0 = grid + tx, tx               # the delta winding blocks the grid's zero sequence
    f = FaultStudy(load("feeder"))
    e = u / sqrt(3)
    assert f.run(2, "3ph").worst == pytest.approx(e / abs(z1), rel=1e-9)
    assert f.run(2, "ll").worst == pytest.approx(sqrt(3) * e / abs(2 * z1), rel=1e-9)
    assert f.run(2, "lg").worst == pytest.approx(3 * e / abs(2 * z1 + z0), rel=1e-9)


def test_ground_fault_behind_delta_looks_like_line_to_line():
    """A 600 V ground fault shows up on the 27.6 kV side as current in two wires, none in the
    ground, and 1/sqrt(3) of the ratio-corrected fault current."""
    net = load("feeder")
    f = FaultStudy(net).run(10, "lg")
    k = [b.name for b in net.branches].index("T2")
    i = np.sort(np.abs(f.branch_abc(k)) * net.ibase(7))
    assert i[0] < 1e-6 and i[1] == pytest.approx(i[2])
    assert i[2] == pytest.approx(f.worst * 0.6 / 27.6 / sqrt(3))
    assert abs(f.b012[k, 0, 0]) < 1e-12


def test_ungrounded_system():
    """Ground fault with no ground path: no current, healthy phases rise to line voltage."""
    net = chain("Yy", "Yy")
    net.gens[0].grounded = False
    f = FaultStudy(net).run(3, "lg")
    assert f.worst == 0
    np.testing.assert_allclose(f.vabc[2], [0, sqrt(3), sqrt(3)], atol=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_currents_balance_at_every_bus(kind):
    net = load("ieee14")
    f = FaultStudy(net, "loadflow").run(9, kind)
    for i, b in enumerate(net.buses):
        if b.id in {g.bus for g in net.gens}:
            continue
        out = sum(f.b012[k, e] for k, br in enumerate(net.branches)
                  for e, end in enumerate((br.f, br.t)) if end == b.id)
        # the prefault load flow still carries load and charging current in positive sequence
        assert abs(out[0] + (f.i012[0] if b.id == 9 else 0)) < 1e-9
        assert abs(out[2] + (f.i012[2] if b.id == 9 else 0)) < 1e-9
