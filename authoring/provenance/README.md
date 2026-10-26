# Provenance

All numerical inputs are deterministic synthetic cases.

* `generate_cases.py` writes the public example `environment/public/case.json`
  (seed 13101): equal cell counts, uniformly shifted meshes, a small isolated
  active set. It is intentionally simple.
* `generate_hidden_v3.py` writes the sealed hidden cases `tests/cases/case1..6.json`.
  They cover the valid input space stated in `OPERATOR.md`: unequal cell counts,
  graded non-uniform meshes with multi-cell overlaps, stronger monitor
  adaptation, and dense stage-2 active sets (seam-wrapping runs, fully active
  cells, and active sets that differ from the unconstrained-violator set).
  Every case is validated against the independent oracle at every
  finite-difference corner the verifier evaluates: the geometry branch, overlap
  topology and strict active set must not change, with margins.
  `authoring/evidence/hidden_case_report.json` records the accepted seeds and
  statistics.

Run either generator from the extracted task root.
