# What the proofs establish

**One detector hit does not pin down a free bend.** In a single drift with known detector coordinate D, a ray of slope m after a bend at z gives x = m(D − z). For positive remaining distance, the slope x/(D − z) reproduces that hit. In normalized coordinates D = 1, bends 0.20 and 0.60 with slopes 0.08 and 0.16 both give x = 0.064. A deterministic estimator using just this hit must return the same value in both cases. The two answers differ by 0.40, so at least one error is at least 0.20. The constant is sharp on this pair. Returning their midpoint 0.40 attains 0.20 in both cases.

[OneRay.lean](OneRay.lean) verifies the algebra, collision and lower bound in rational arithmetic. This is the mathematical example shown in the film. It explains why another observation can matter. The best choice of observation still requires evidence.

[Steering.lean](Steering.lean) is a separate, conditional two-world steering argument. Under its distance inequality, monotone losses and a feasible balancing point on the segment, no command can reduce the worst loss below that value. The statement assumes that point exists. It concerns two alternatives.

Neither proof certifies the full column, simulator, input images, fit, regression coefficients, uncertainty, measured improvement or hardware behavior. Neither establishes that the argument is new in the literature.

## Classical background

The example combines [free-space ray transfer, Leiden optics notes §2.1, Eq. 2.2](https://home.physics.leidenuniv.nl/~exter/CQO/CQO.pdf#page=13) with the elementary indistinguishable-data case of the [two-point argument, Polyanskiy and Wu §31.1](https://people.lids.mit.edu/yp/homepage/data/itbook-2022.pdf#page=536). The normalized construction and Lean files are ours. The practical contribution is using the RMS radius of the detector spot to learn a systematic discrepancy and testing the correction at matched image cost.

## Recheck

Both files use Lean 4.27.0 and its standard library. Set LEAN to an existing executable and run `bash check.sh` in this folder. [Recorded output](verified.txt) includes the axioms of each result. There are no admitted steps or external proof dependencies.
