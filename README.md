# Grid fault solver

A power system analysis tool written from scratch in Python. It solves load flow, works out short
circuit currents, checks what happens when any one line is lost, and sets overcurrent relays on a
27.6 kV feeder. I used it to answer one question: how much solar can that feeder take?

Everything here is calculated. Nothing has been measured on real equipment, and the feeder is made up.

![IEEE 14 bus load flow](images/ieee14.png)

## Run it

```
pip install -r requirements.txt
python -m gridfault flow ieee14          # load flow, add --method fdlf for fast decoupled
python -m gridfault fault feeder --bus 7 --type lg --zf 40
python -m gridfault n1 ieee30            # lose each branch in turn
python -m gridfault relays               # settings and margin check
python -m gridfault hosting              # solar study, takes longer than the rest
python -m gridfault plot                 # writes images/
python -m pytest -q
```

Cases are JSON files in `gridfault/data`. You can pass the path of your own.

## How it works

* **Load flow.** Newton-Raphson with a sparse Jacobian. A generator that hits its reactive power limit
  stops holding voltage and is solved as a load bus. Fast decoupled is there for comparison.
* **Faults.** Three phase, line to ground, line to line and double line to ground, by symmetrical
  components (splitting unbalanced currents into three balanced sets). Transformer windings decide
  where ground current can flow, for any mix of wye, grounded wye and delta.
* **Losing a branch.** Every branch is removed and the case solved again. Results are ranked by
  overload and by voltage. Buses that get cut off are listed with the load they lose.
* **Relays.** IEC inverse time curves. Pickup comes from load, time dial is set from the far end back
  to the station so each relay waits 0.3 s for the next one. All fault types at all buses are checked.

## How it was checked

* IEEE 14 bus: within 0.0014 pu and 0.02 degrees of the published solution.
* IEEE 30 bus: within 0.0007 pu and 0.43 degrees. The solver also finds bus 2 at its 50 Mvar limit and
  1.043 pu, as published. The angle gap traces to line 1-3. The archive lists x = 0.1652, but its own
  angles fit 0.1852 to within 0.06 degrees. I kept the listed value.
* pandapower (used only in the tests) agrees to 1e-6 pu on both cases and on every single-branch
  outage. Its copy of the 30 bus case has the generator reactive limits with the wrong sign, so the
  test corrects that first.
* Feeder faults agree with pandapower's IEC 60909 calculation to 0.1 percent at every 27.6 kV bus.
* A second fault solver in `tests/abc_model.py` works directly on phases a, b and c with no sequence
  networks. It matches for all 81 pairs of winding connections.

## Results

**Losing line 1-2** is the worst case in both IEEE systems. The generators run out of reactive power
and no solution is found at full load. The 14 bus case solves up to 97 percent of load, the 30 bus
case up to 90 percent. With the reactive limits ignored both look fine, which would be misleading.

**Relays.** With the very inverse curve the smallest margin is 0.306 s against a 0.3 s target.

![Relay curves](images/relays.png)

**Solar.** Load is at 25 percent of peak and all the solar is at the far end of 15 km of line.

| Station voltage set point | Lowest voltage at peak load, no solar | Solar before 1.06 pu |
|---|---|---|
| 1.05 | 1.012 | 9.75 MW |
| 1.04 | 1.004 | 15.5 MW |
| 1.03 | 0.989 | 24 MW |
| 1.02 | 0.982 | 37 MW |

At 1.02 pu voltage is no longer the limit, and the feeder is still above 0.94 pu at peak. The feeder
relay is next. Above 18 MW it starts timing for a fault on a neighbouring feeder, though it is slow
enough that the neighbour should clear first. Above 26.5 MW it would trip on normal export. Having the
inverters absorb reactive power fixes the voltage but adds current, so that number drops to 23 MW.

## Limits

* The IEEE cases have no zero sequence data, generator fault impedances, winding connections or line
  ratings. Those are my assumptions, listed in each data file.
* The feeder is synthetic. Its lengths, loads and impedances are round numbers, not utility data.
* The load flow assumes balanced phases. Single phase rooftop solar would reach a limit sooner.
* Faults leave out load current, DC offset and motor contribution. Inverters are a fixed 1.2 pu source.
* "No solution found" is strong evidence of a voltage problem, not a proof.
* The 1.06 pu limit and the 60 percent reverse power limit come from Kitchener-Wilmot Hydro's
  2015 generator connection guide. I have not read the CSA voltage standard itself.

## Data

IEEE cases: University of Washington Power Systems Test Case Archive. 30 bus plot layout: pandapower.
