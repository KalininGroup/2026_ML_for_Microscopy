# How much do travel limits reveal?

**Scope.** The observer knows the sampling design and static relative bounds. Every legal destination must be reachable in one charged request. Reset costs one request. This model excludes sequential boundary flags, restricted actuator motion and past episodes. A PASS only tests the chosen final-stop threshold. Check visitation separately. At budget one, only the starting point can be visited or selected.

This command estimates how often someone who knows the sampling design and travel limits could stop at the expert setting without reading a pixel. It also calculates the probability that a blind route could **visit** the target. An instrument might pass through the right setting without knowing to stop.

Run inside this directory with Python 3.11 or later. No third-party packages are required.

```sh
python -B geometry.py --design wall --width 7 --budget 25
python -B geometry.py --design translated --width 9 --budget 25
python -B geometry.py --design balanced --width 4 --budget 25
python -B -m unittest -v
```

The wall and translated options take the original recorded grid width. The balanced option takes the window width. It enumerates independent start and target positions inside that window. In the 4³ example there are 64 targets for each start. The probability of a correct blind stop is 1/64. A route visiting 25 distinct settings covers 25/64 of possible targets.

## Audit another finite design

Run `python -B geometry.py --csv example.csv --budget 2` with these example rows. The last column is optional. It defaults to one. Each row describes a possible world. Sample weights need only be proportional to probabilities.

```csv
lower_z,lower_x,lower_y,upper_z,upper_x,upper_y,target_z,target_x,target_y,weight
0,0,0,0,0,1,0,0,0,1
0,0,0,0,0,1,0,0,1,3
```

Use integer grid offsets relative to the starting position. Z denotes focus. X and Y are the stigmators. The program groups rows by the six visible limits. It uses target labels solely to count the conditional probability of each target. Duplicate outcomes contribute their combined weight. Here, both cases show the same limits. The best blind final guess succeeds with probability 0.75. Both positions can be visited.

The first frame costs one request. Every subsequent move to any point inside the box costs one. With one request, only the starting point can be reached. For each visible box and budget of at least two, the optimal final guess chooses the most probable target. The best blind visit route includes the starting point plus the most probable remaining targets up to the budget. The output averages over boxes by probability mass.

This model excludes pixel feedback, dynamic status signals, travel-dependent costs and knowledge retained between episodes. It cannot certify hardware performance or rule out other information leaks. The [archived benchmark](../diagnostics/Window%20325/README.md) supplies the two reference designs. Tests compare all 80 archived counts and the equal-date translated mean. These are checks on previously evaluated data.

## Physical step sizes, weighted starts and plots

`python -I -B diagnose.py --design translated --width 9 --max-stop 0.02 --plot local.svg` prints JSON and saves a [diagnostic plot](translated.svg). Choose a new output path. Use `--json worlds.json` instead of the design and width for a finite set of boxes. This example uses a spacing of 20, 60 and 60 in the three instrument axes.

```json
[{"lower":[-20,-60,-60],"upper":[20,60,60],"step":[20,60,60],"target":[0,0,0],"mass":1,"starts":[[[0,0,0],2],[[20,0,0],1]]}]
```

In Python call `diagnose(grids(boxes), budget=25, maximum=0.02)`. Bounds, starts and targets must land on the specified grid. Per-box start weights are normalized before multiplying by box mass. Omit starts for a uniform grid. Use `diagnose(cases, budget, maximum)` directly for arbitrary finite weighted cases already expressed in relative grid units. Each case must describe information visible to the policy. A precise global coordinate, instrument ID, varying step sizes visible to the controller or any other side channel must be conditioned on separately. Correlated starts are allowed. Each legal destination must be reachable in one request. A graph with restricted transitions needs a different reachability model.

For translated windows of half-width m, the number of observable starting offsets is (2m+1)³. Each observation admits one correct guess among the equally weighted cases. Dividing by the 8(2m)³ starts gives the exact closed form implemented by `translated_ceiling(m)`. This formula applies to the specific translation and intersection rules in the archived study.

PASS means the blind final-stop probability is no higher than your supplied threshold. Also inspect the visit probability, centered mass and conditional candidate counts before using the benchmark. A low final-stop value can coexist with a short candidate list. A pass cannot exclude other forms of leakage.


## Which facts can a blind controller see?

Custom JSON grids now condition on the physical step tuple as well as relative bounds. To model hidden step sizes explicitly, call grids(specs, reveal_step=False). With 64 equally probable boxes of width four and a unique step tuple for each target, the static stop ceiling changes from 1/64 to 1. Presets and four-column Python case tuples carry no step metadata. A pass refers only to the listed observations and one-request reachability. It says nothing about sequential feedback, pixels or an unknown start distribution. On a width-four lattice, 56 of 64 positions are on a face. Even a sign cue can help exploit that geometry.
