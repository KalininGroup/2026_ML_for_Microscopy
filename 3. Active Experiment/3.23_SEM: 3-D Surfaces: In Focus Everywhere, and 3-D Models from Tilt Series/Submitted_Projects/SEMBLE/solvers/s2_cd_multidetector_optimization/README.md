# S2 c and d multidetector optimization

This solver acquires a sparse InLens focus stack, a full SE2 stack and four BSD quadrants at one WD. The All-in-Focus image uses pixels from the SE2 stack. BSD constrains local slopes in the focus-derived height map.

- S2-c uses five SE2 focus planes in the tested configuration, two InLens images at +5 degrees, and a return-to-zero control. Local focus evidence checks the substrate estimate.
- S2-d uses 17 SE2 focus planes in the tested configuration, samples InLens at every other plane, and uses two-scale focus, detector confidence and pore focus at zero tilt.

The focus grid comes from scout frames and can vary by field. The solver uses the episode's microscope and returns the three arrays the bench expects. Run it on the EDMORE twin with:

```sh
python -m bench.run --solver s2_cd_multidetector_optimization --tasks S2-c,S2-d --seeds 881 --backend edmore
```
