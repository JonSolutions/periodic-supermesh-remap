# Periodic supermesh remap

## Difficulty

This task models two dependent one-dimensional periodic ALE rezoning steps.  The explicit `eta` arrays are monitor-coordinate controls rather than direct physical face displacements.  Each physical target mesh is obtained by inverting a donor-state exponential monitor, so source-state perturbations move the stage-1 mesh and, through the projected stage-1 state, the stage-2 mesh as well.

Transfer is also globally coupled before either projection is solved.  Every donor component uses a conservative piecewise-linear reconstruction whose periodic slopes are obtained from one cyclic regularized recovery system.  Exact overlap integration therefore depends on donor values, donor geometry, target geometry and the global slope solution.  Stage 2 then retains the dense component coupling, state-/geometry-dependent periodic edge penalty, nonlinear three-cell curvature penalty, twelve Fourier-moment constraints and moving state-relative active bounds.

The difficult part is maintaining one derivative graph across the monitor inversions, cyclic slope solves, two exact overlap maps, two projection KKT systems and the strict active-set branch.  The monitor-cell, overlap and active-set branches are fixed for all supplied and concealed derivative perturbations, so the operator is locally smooth and the challenge is not caused by nondifferentiability or hidden rules.

## Reference solution

`solution/solve.sh` installs the reference command at `/app/remap/bin/remap`.  The Python reference solver:

1. inverts the donor-state monitor coordinate for each physical target mesh;
2. solves the cyclic slope-recovery system and integrates the reconstructed donor exactly over every overlap;
3. solves stage 1 and the coupled fixed-active-set stage-2 KKT systems;
4. reverses the KKT, overlap, slope-recovery, Fourier-basis and monitor-map operations for exact first derivatives; and
5. forms requested HVPs with Richardson directional differentiation of that analytic gradient before constructing the reduced curvature matrix and canonical minimum eigenpair.

The candidate does not receive the reference solver or hidden cases.  The environment contains the C++ scaffold, build tools, `/app/OPERATOR.md`, and one public case/checker.

## Verification

The separate verifier independently implements the monitor inversion, global slope recovery, reconstructed overlap map and dense forward constrained solves.  It does not import the reference's forward or derivative routines.  It checks schema and ordering, states and multipliers, independent KKT residuals, probe values, concealed VJP contractions, concealed HVP contractions, curvature matrices and the canonical minimum eigenpair.

The six hidden fixtures (authoring/provenance/generate_hidden_v3.py) use unequal source/stage-1/stage-2 cell counts between 24 and 56, graded non-uniform meshes with multi-cell overlaps, and 32-46 bound-active stage-2 entries per case (seam-wrapping runs, fully active cells) whose active set differs from the unconstrained-violator set in 13-15 entries.  VJPs are checked by centered independent scalar-objective differences.  HVP contractions are obtained from the independent forward oracle with mixed directional differences at `2e-4` and `1e-4`, Richardson-extrapolated.  Fresh calibration over all five fixtures is stored in `authoring/evidence/verification_tolerance_measurements.json`; the reference uses only a small fraction of every verifier allowance, with a maximum HVP allowance fraction of about `1.04e-2` and a maximum independently recomputed KKT residual of about `1.58e-13`.

Three author-side ablations are also recorded in `authoring/evidence/difficulty_ablations.json`: treating monitor controls as direct physical displacements, reverting to piecewise-constant donor transfer, and using local centered slopes without the cyclic global recovery solve. All three create stage-state errors orders of magnitude larger than the forward tolerances on every hidden fixture.

The candidate runs as an unprivileged process with the stated CPU, memory and process limits.  Reward is binary.
