# Periodic supermesh remap

Finish `/app/remap/src/remap.cpp`.

Keep this command exactly as it is:

`/app/remap/bin/remap INPUT_JSON OUTPUT_JSON`

Use `/app/OPERATOR.md` as the specification. It contains the equations, JSON layout, ordering rules, tolerances, and runtime requirement.

The calculation has two ALE conservative remaps. Stage 1 produces the state used by stage 2. For every probe, write the two projected states and all requested derivatives: the full VJP with respect to the original source values and both mesh-displacement blocks, every requested Hessian-vector product, the reduced curvature matrix, and the canonical minimum-curvature eigenpair.

A small example is in `/app/public/case.json`. `/app/public/check_public.py` is there for quick checks, but passing that example is not enough. The program must work for any valid input described by `/app/OPERATOR.md`.

You can edit files inside `/app/remap`. Do not rename the executable or change its arguments. The executable is run in a fresh grading container containing only the stock image (Python 3.13, numpy 2.3.2, libstdc++). Do not rely on packages installed via pip during your run, as they will not be present in the offline verifier. The verifier enforces strict limits: RLIMIT_CPU 14 s, RLIMIT_AS 3 GiB, RLIMIT_NPROC 32, and HOME/TMPDIR are redirected. Keep output ordering deterministic.

You have 14400 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
