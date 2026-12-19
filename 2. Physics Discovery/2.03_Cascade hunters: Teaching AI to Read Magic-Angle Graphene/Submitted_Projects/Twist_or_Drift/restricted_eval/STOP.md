# Early exclusion of provably ineligible trajectories

The first four nominal 0.33 K solver runs show repeated failed iterates at
small fillings. This computational amendment follows the low-temperature
pilot and the already fixed 6 K forecast. Neither angle has been compared.
The admission criterion is unchanged. Keep those four pilot sweeps running
to the end where possible. For the other 82 candidates stop a trajectory
only when completing every future row successfully could not make it eligible.
This applies to the single-temperature library and, a fortiori, to a
common-row restriction. Always retain any reported failures.

At each saved state append the convergence and absolute filling check
to the actual prefix. Complete this prefix by assigning success to every
future requested tick through +4.0. If even this best case violates the
required zero, count of at least 34, upper coverage through 3.5 or maximum
gap 0.3 before reaching 3.5, the solver can stop. Dropping additional rows
cannot repair a failed constraint. The implementation separates failed
from unattempted ticks in an auditable certificate. This does not estimate
the total unconverged fraction among unattempted rows. Validate the rule
on complete trajectories and recheck all remaining states on the CPU.
