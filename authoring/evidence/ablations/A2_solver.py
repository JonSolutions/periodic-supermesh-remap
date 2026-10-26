#!/usr/bin/env python3
# Ablation A2: textbook one-change-per-iteration active set with a small budget;
# warns and continues if it has not converged (as agents often do).
import sys; sys.path.insert(0, '/app/remap/src'); import numpy as np, ref_impl as R
_orig = R.solve_projection_coupled
def capped(stage, H, B, b, budget=12):
    if 'bound_lower_ratio' not in stage: return _orig(stage, H, B, b)
    lo, hi = R._stage2_bounds(stage, H)
    st = dict(stage); st.pop('bound_lower_ratio'); st.pop('bound_upper_ratio')
    Yu, Lu, _, _ = _orig(st, H, B, b)
    alo, ahi = Yu < lo, Yu > hi; Y, lam = Yu, Lu.reshape(-1)
    for _ in range(budget):
        Y, lam, D, stat = R._solve_fixed_active(stage, H, B, b, alo, ahi, Y, lam)
        free = ~(alo | ahi)
        vlo = np.where(free, lo - Y, -np.inf); vhi = np.where(free, Y - hi, -np.inf)
        if max(vlo.max(), vhi.max()) > 2e-11:
            if vlo.max() >= vhi.max(): alo[np.unravel_index(np.argmax(vlo), Y.shape)] = True
            else: ahi[np.unravel_index(np.argmax(vhi), Y.shape)] = True
            continue
        blo = np.where(alo, -stat, -np.inf); bhi = np.where(ahi, stat, -np.inf)
        if max(blo.max(), bhi.max()) > 2e-10:
            if blo.max() >= bhi.max(): alo[np.unravel_index(np.argmax(blo), Y.shape)] = False
            else: ahi[np.unravel_index(np.argmax(bhi), Y.shape)] = False
            continue
        break
    else:
        Y, lam, D, stat = R._solve_fixed_active(stage, H, B, b, alo, ahi, Y, lam)
        sys.stderr.write('warning: active set not converged, continuing\n')
    return Y, lam.reshape(4, 3), D, alo.astype(np.int8) - ahi.astype(np.int8)
R.solve_projection_coupled = capped
R.main()
