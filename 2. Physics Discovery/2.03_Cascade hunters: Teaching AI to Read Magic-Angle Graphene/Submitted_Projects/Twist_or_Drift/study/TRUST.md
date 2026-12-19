# Test of the margin and range rule on genuine off-grid spectra

17 December 2026 UTC. A post hoc transfer test prompted by Claude's second
margin result. We have already examined the unfavourable margin rankings
in MARGINS.md, the established development/assessment split and the
C2 outcomes. This new cross-check changes no optimiser or threshold.

Use the 144 existing independent numerical spectra and all 16 disjoint
40 by 16 tiles of each from MARGINS.md. The first 48 remain development.
Report the principal comparison for catalogues A and B combined (96
sweeps, 1,536 profiled estimates). Hold the activity threshold exactly
at 0.10. Apply R1 (best different angle at least 10% worse in loss),
R2 (also require an angle strictly between 1.00 and 1.10), and the
interior-only rule. Count a failure when the angular error is above
0.02 degrees, using integer thousandths. Compare R2 to all calls with
the C2 criterion of a reduction by half and negative upper confidence
limit on the change. Use a ratio of sums with 20,000 paired family
resamples within catalogue, seed 912669. Retain the C2 minimum counts
and report undefined draws. Count how many distinct spectra have at
least one trusted tile. Repeat for known instruments, A and B separately,
and the full views. Cases where no tile is trusted make no angle claim.

At equal coverage compare ranking by margin, absolute loss, and geometry
prior from the original 48 only. Report min and max possible errors
at the cutoff in case of ties. Compare each registration separately.
For the earlier quantum reference and control maps apply R2 if the
needed per-template data are present. This is diagnostic only.
This test deliberately changes both the fitter and the generative
mechanism compared with C2. Performance need not carry over.
