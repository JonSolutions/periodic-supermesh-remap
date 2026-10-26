# Numerical contract

This task models two successive conservative rezoning steps on a one-dimensional periodic domain of length `period`. The state consists of four strictly positive cell-average scalar concentrations. Each rezoning stage first obtains its physical target mesh by inverting a donor-state monitor coordinate, transfers a globally recovered conservative piecewise-linear donor field through the exact supermesh overlaps, then applies a positive conservative correction.

The input JSON has `format_version = 12`. Arrays are interpreted in file order. All computations use real double precision.

The periodic seam is the fixed coordinate gauge at `x = 0 = period`; only interior faces move. Hidden cases are constructed so that all supplied perturbations stay on one overlap topology and all deformed meshes remain strictly ordered.

Valid inputs are not limited to the shape of the public example. The source mesh and the two stage meshes may have different numbers of cells. Meshes may be strongly non-uniform, so a target cell can overlap one donor cell or several. Any number of stage-2 bound constraints may be active, in any pattern: runs of neighbouring cells, runs that wrap across the seam, or all four components of one cell. Every guarantee stated in this document (strict ordering, a fixed monitor branch and overlap topology, and a unique minimizer with strict complementarity on a fixed active set) holds with margin for every hidden case and every perturbation used to check it.

## Independent variables

Let the original source state be `S[i,c]`, `c = 0..3`. Stage 1 has one control-coordinate displacement for each interior target face, `eta1[j]`, and stage 2 has one such displacement for each of its interior target faces, `eta2[j]`. These are not direct physical face displacements; the physical meshes are defined by the monitor inversion below.

The independent-variable order is

`vec(S row-major), eta1, eta2`.

Every supplied direction uses this same order.

## Monitor-driven mesh geometry

A stage's `faces0` and `eta` define a strictly ordered **monitor-coordinate** target grid

`u[0] = 0`,

`u[j] = faces0[j] + eta[j-1]` for `j = 1..n-1`,

`u[n] = period`.

The physical target faces are obtained from the donor mesh and donor state.  Let the donor faces be `d[0..m]`, donor cell averages be `X[i,c]`, and donor cell length be `D[i] = d[i+1]-d[i]`.  Each stage supplies positive `monitor_strength` and a positive four-vector `monitor_coeff`. Define the piecewise-constant monitor density

`rho[i] = exp(monitor_strength * sum_c monitor_coeff[c] * X[i,c])`,

its cell monitor mass

`q[i] = rho[i] * D[i]`,

the prefix monitor mass `C[i] = sum_(r<i) q[r]`, and total `Q = sum_i q[i]`.

The physical face `face[j]` is the unique point whose cumulative donor monitor mass is `(u[j]/period)*Q`.  If that value lies in donor cell `i`, then

`face[j] = d[i] + ((u[j]/period)*Q - C[i]) / rho[i]`.

The stored seam remains fixed: `face[0]=0` and `face[n]=period`.  Stage 1 uses the original source mesh and source state as its donor for this monitor inversion.  Stage 2 uses the **projected stage-1 physical mesh and projected stage-1 state**.  Thus changing the original source values can move both physical target meshes even when both `eta` blocks are held fixed.

All valid inputs have strictly ordered monitor coordinates and strictly ordered physical meshes.  The supplied HVP perturbations and concealed directional checks keep every interior target face in the same donor monitor cell, so the locally smooth branch above is the derivative branch to use.

Once the physical target faces are known, their cell length is

`L[t] = face[t+1] - face[t]`.

For the first Fourier mode, with `k = 2*pi/period`, define the three exact cell-integral basis rows

`B[t,0] = L[t]`,

`B[t,1] = (sin(k*face[t+1]) - sin(k*face[t])) / k`,

`B[t,2] = (cos(k*face[t]) - cos(k*face[t+1])) / k`.

These are the integrals of `1`, `cos(k x)`, and `sin(k x)` over the physical cell. They are used as the conserved large-scale moments on the periodic mesh. The source mesh is fixed and its basis rows are computed by the same formulas.

## Globally recovered conservative donor reconstruction

Transfer is not piecewise constant.  Before intersecting a donor mesh with a target mesh, recover one periodic slope vector `m[i,c]` for every donor cell and component.

Let the donor center be

`center[i] = 0.5*(d[i]+d[i+1])`.

For periodic neighbors use unwrapped centers across the seam: when `i+1` wraps to cell `0`, add `period` to that center; when `i-1` wraps to cell `m-1`, subtract `period`.  With those unwrapped neighbor centers define

`g[i,c] = (X[(i+1) mod m,c] - X[(i-1) mod m,c]) / (center_plus - center_minus)`.

Each target stage supplies a positive scalar `reconstruction_tau`.  The slopes are the unique solution of the cyclic global recovery system

`(1 + 2*reconstruction_tau) * m[i,c]`

`  - reconstruction_tau * m[(i-1) mod m,c]`

`  - reconstruction_tau * m[(i+1) mod m,c] = g[i,c]`.

Within donor cell `i`, reconstruct

`P_i,c(x) = X[i,c] + m[i,c]*(x-center[i])`.

Because the linear term is centered in the cell, its integral over the whole donor cell is exactly `D[i]*X[i,c]`, so the reconstruction preserves each donor cell average.

For every positive overlap segment `[a,b]` between donor cell `i` and target cell `t`, accumulate the exact component integral

`I[t,i,c] = X[i,c]*(b-a)`

`  + 0.5*m[i,c]*((b-center[i])^2 - (a-center[i])^2)`.

Then

`H[t,c] = sum_i I[t,i,c] / L[t]`.

The overlap partition is still the exact physical interval intersection on `[0,period]`.  Hidden perturbations preserve both the monitor-cell branch and the donor/target overlap topology, but physical face locations, recovered slopes, segment lengths and target lengths all vary and must be differentiated.

Stage 1 transfers from the fixed source mesh/state to the adaptive stage-1 physical mesh using `stage1.reconstruction_tau`. Stage 2 transfers from the adaptive stage-1 physical mesh and projected stage-1 state to the adaptive stage-2 physical mesh using `stage2.reconstruction_tau`.

## Positive conservative projection

At each stage, the transferred positive state `H` is corrected to `Y` by minimizing, over positive `Y[t,c]`,

`Phi = sum_(t,c) B[t,0] * (`

`        alpha[t,c] * (Y[t,c]*log(Y[t,c]/H[t,c]) - Y[t,c] + H[t,c])`

`      + 0.5*beta[t,c]*(Y[t,c]-H[t,c])^2 )`

subject, independently for every component `c`, to preservation of the three periodic moments:

`sum_t B[t,0] * Y[t,c] = rhs[c,0]`,

`sum_t B[t,1] * Y[t,c] = rhs[c,1]`,

`sum_t B[t,2] * Y[t,c] = rhs[c,2]`.

``alpha` and `beta` are strictly positive. The inputs are chosen so the positive minimizer is unique and the three constraint rows are independent.

**Stage-2 component coupling.** Stage 2 also contains `component_coupling[t,c,d]`, a symmetric positive-semidefinite 4-by-4 matrix for each target cell `t`. Add the following term to its objective, summing over stage-2 cells:

`0.5 * sum_t B2[t,0] * sum_(c,d) component_coupling[t,c,d] * (Y2[t,c]-H2[t,c]) * (Y2[t,d]-H2[t,d])`.

Stage 1 has no component-coupling term. The four concentration components share their stage-2 stationarity equations through this quadratic penalty, but retain **twelve separate moment constraints** (three per component). The stage-2 multipliers are still returned as four rows of three values each.

`component_coupling` is fixed input data, not an independent differentiation variable. Its off-diagonal terms are generally nonzero. The coupled projection is strictly convex on its feasible domain due to the entropy and positive quadratic terms. This term is present in the public example as well as every graded case.

**Spatial correction edges.** The stage-2 correction also has a periodic nearest-neighbor penalty. This is separate from the per-cell component coupling. For each target cell `t`, let `v=(t+1) mod n2`, `delta[t,c]=Y2[t,c]-H2[t,c]`, and

`edge_residual[t,c]=delta[v,c]-delta[t,c]-edge_target[t,c]`.

The fixed input `edge_metric[t,c,d]` is a symmetric positive-semidefinite 4-by-4 matrix for the directed edge `t -> v`. The fixed positive input `edge_strength[t]` and nonnegative input `edge_sensitivity[t]` define the *variable* edge weight

`harmonic_length[t] = 2*L2[t]*L2[v]/(L2[t]+L2[v])`,

`w[t] = edge_strength[t]*harmonic_length[t]*(1 + edge_sensitivity[t]*H2[t,0]*H2[v,1])`.

Add to the stage-2 objective

`0.5 * sum_t w[t] * sum_(c,d) edge_residual[t,c]*edge_metric[t,c,d]*edge_residual[t,d]`.

The last edge couples the last and first stored cells across the fixed periodic seam. The entropy and positive local quadratic terms keep the objective strictly convex, and the supplied cases have unique strictly positive minimizers.

**Periodic curvature triples.** Stage 2 has one more correction regularizer, acting on periodic three-cell second differences. For each target cell `t`, let `u=(t-1) mod n2`, `v=(t+1) mod n2` and keep `delta[t,c]=Y2[t,c]-H2[t,c]`. Define

`curvature_residual[t,c] = delta[u,c] - 2*delta[t,c] + delta[v,c] - curvature_target[t,c]`.

The fixed input `curvature_metric[t,c,d]` is a symmetric positive-semidefinite 4-by-4 matrix. The fixed positive vectors `curvature_strength[t]` and `curvature_nonlinearity[t]`, together with nonnegative `curvature_sensitivity[t]`, define

`curvature_span[t] = (L2[u] + 2*L2[t] + L2[v]) / 4`,

`curvature_weight[t] = curvature_strength[t] * curvature_span[t] * (1 + curvature_sensitivity[t] * H2[u,2] * H2[v,3])`.

Let

`q[t] = sum_(c,d) curvature_residual[t,c] * curvature_metric[t,c,d] * curvature_residual[t,d]`.

Add the strictly convex term

`sum_t curvature_weight[t] * (0.5*q[t] + 0.25*curvature_nonlinearity[t]*q[t]^2)`

to the stage-2 objective. The hidden cases keep the minimizer strictly positive and the complete constrained objective strictly convex.

**State-relative stage-2 monotonicity box.** Stage 2 additionally contains two `n x 4` arrays, `bound_lower_ratio` and `bound_upper_ratio`, with strictly positive entries and `bound_lower_ratio[t,c] < bound_upper_ratio[t,c]`. The final stage-2 state is constrained by

`bound_lower_ratio[t,c] * H2[t,c] <= Y2[t,c] <= bound_upper_ratio[t,c] * H2[t,c]`.

These inequalities are part of the stage-2 projection itself, not a post-processing clip. The moment constraints remain exact. Valid inputs guarantee a unique feasible minimizer, strict complementarity at every active bound, and a fixed active set for all supplied `hvp_step` perturbations and for the hidden directional checks. Typically some entries are lower-active, some upper-active, and most are free.

For a free component, the stage-2 stationarity equation below is exactly zero. At a lower-active component its left-hand side is nonnegative; at an upper-active component it is nonpositive. The returned `dual` still contains only the twelve moment multipliers; bound multipliers are not output. Derivatives are those of the locally smooth strict-active-set branch.

Let the associated moment multipliers be `lambda[c,0..2]`. Use the stationarity convention

`B[t,0] * ( alpha[t,c]*log(Y[t,c]/H[t,c]) + beta[t,c]*(Y[t,c]-H[t,c]) )`

`+ B[t,0]*lambda[c,0] + B[t,1]*lambda[c,1] + B[t,2]*lambda[c,2] = 0`.

For stage 2 the left-hand side additionally contains the partial derivative with respect to `Y2[t,c]` of the component-coupling, edge and curvature terms, with `H2`, the cell lengths and all weights held at their values for the current transfer. The sign conventions for the stationarity residual at active bounds, stated above, refer to this full left-hand side.

For stage 1, the right-hand side is the fixed source moments:

`rhs1[c,j] = sum_i Bsource[i,j] * S[i,c]` for `j = 0..2`.

For stage 2, the donor is the projected stage-1 field on the deformed stage-1 mesh:

`rhs2[c,j] = sum_t B1[t,j] * Y1[t,c]` for `j = 0..2`.

Thus the second conservative correction depends on both the stage-1 projected values and the stage-1 face positions.

## Scalar diagnostics

Each probe represents a quadratic profile-misfit objective of the kind used when differentiating remap operators inside mesh optimization or data-assimilation workflows.

For a probe, define

`J = 0.5*final_scale * sum_(u,c) B2[u,0] * final_weight[u,c] * (Y2[u,c]-final_reference[u,c])^2`

`  + 0.5*stage1_scale * sum_(t,c) B1[t,0] * stage1_weight[t,c] * (Y1[t,c]-stage1_reference[t,c])^2`

`  + 0.5*mesh1_scale * sum_j mesh1_weight[j] * eta1[j]^2`

`  + 0.5*mesh2_scale * sum_j mesh2_weight[j] * eta2[j]^2`.

All probe weights are supplied in the input and are positive.

## VJP and Hessian-vector products

For every probe return the complete gradient

`g = dJ/dx`

in the independent-variable order defined above. The JSON output splits this vector into source-state, stage-1-shape, and stage-2-shape blocks.

For every supplied direction `d`, return the complete Hessian-vector product

`h = (d^2 J / dx^2) d`.

The derivative is the derivative of the fully converged two-stage operator, as a function of all independent variables, on the locally smooth branch described above.

## Reduced curvature

For supplied directions `d_0, ..., d_(m-1)` and their Hessian-vector products `h_0, ..., h_(m-1)`, report

`C[i,j] = 0.5 * (dot(d_i,h_j) + dot(d_j,h_i))`.

Return the smallest algebraic eigenvalue of `C` and a unit Euclidean eigenvector. If the minimum eigenvalue is repeated, any unit vector in its minimum eigenspace is mathematically acceptable; choose deterministically on identical input. The verifier checks the minimum eigenvalue and eigenpair residual, not a particular basis of that eigenspace. Canonicalize the sign so the first component whose absolute value exceeds `1e-12` is positive.

## Input layout

`source` contains exactly:

- `ids`: one cell id per source cell;
- `faces`: the fixed source faces, length `n_source+1`;
- `state`: an `n_source x 4` positive matrix.

Each of `stage1` and `stage2` contains exactly:

- `ids`: one id per target cell;
- `shape_ids`: one id per interior moving face;
- `faces0`: base monitor-coordinate faces, length `n+1`;
- `eta`: interior monitor-coordinate displacements, length `n-1`;
- `monitor_strength`: a positive scalar used by the donor-state monitor density;
- `monitor_coeff`: a positive four-vector used by the donor-state monitor density;
- `reconstruction_tau`: a positive scalar for the periodic global slope-recovery system;
- `alpha`: an `n x 4` positive matrix;
- `beta`: an `n x 4` positive matrix.
- Stage 2 only: `component_coupling`, an `n x 4 x 4` array of symmetric positive-semidefinite matrices with nonzero off-diagonal entries.
- Stage 2 only: `edge_metric`, an `n x 4 x 4` array of symmetric positive-semidefinite edge matrices, `edge_strength`, a positive vector of length `n`, `edge_sensitivity`, a nonnegative vector of length `n`, and `edge_target`, an `n x 4` signed edge-residual target. The final edge connects cells `n-1` and `0`.
- Stage 2 only: `curvature_metric`, an `n x 4 x 4` array of symmetric positive-semidefinite triple metrics, `curvature_strength` and `curvature_nonlinearity`, positive vectors of length `n`, `curvature_sensitivity`, a nonnegative vector of length `n`, and `curvature_target`, an `n x 4` signed second-difference target. Triple `t` always uses cells `(t-1,t,t+1)` modulo `n`.
- Stage 2 only: `bound_lower_ratio` and `bound_upper_ratio`, `n x 4` positive arrays defining the state-relative inequality box above.

`probes` and `directions` have the fields used in the formulas above. Direction entries are sparse; missing coordinates are zero.

Every input object also contains `hvp_step`, a float.

## Output

Write one JSON object with exactly these top-level keys:

`format_version`, `stage1`, `stage2`, `probes`.

`format_version` is the integer `12`.

`stage1` and `stage2` each contain exactly `state` and `dual`. `state` is the projected target-state matrix in target-cell order. `dual` is a four-row matrix where row `c` is `[lambda[c,0], lambda[c,1], lambda[c,2]]`.

Each probe result contains exactly:

`id`, `value`, `source_vjp`, `stage1_shape_vjp`, `stage2_shape_vjp`, `hvp_batch`, `curvature_matrix`, `min_curvature`.

`source_vjp` contains one object per original source cell, in input order, with keys `id` and `vjp_state`, where `vjp_state` contains four numbers.

`stage1_shape_vjp` and `stage2_shape_vjp` contain one object per moving interior face, in `shape_ids` order, with keys `id` and `vjp_shape`.

Each `hvp_batch` item has keys `id`, `source_hvp`, `stage1_shape_hvp`, and `stage2_shape_hvp`, with the same ordering and fields `hvp_state` or `hvp_shape`.

`curvature_matrix` is an `m x m` nested array. `min_curvature` contains exactly `eigenvalue` and `eigenvector`.

All output numbers must be finite JSON numbers. Preserve every input id exactly.

## Accuracy and runtime

Forward projected states and probe values are checked at approximately `3e-7` relative scale. Projection multipliers are checked at approximately `3e-6`. First derivatives are checked through sealed directional identities at approximately `4e-5`. Second-order identities are checked at approximately `1e-4`. The submitted reduced curvature matrix must be internally consistent with the submitted HVPs to approximately `3e-6`.

A normal hidden-case invocation must finish within 14 seconds on the configured CPU environment.
