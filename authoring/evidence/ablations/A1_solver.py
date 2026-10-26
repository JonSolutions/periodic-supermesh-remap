#!/usr/bin/env python3
# Ablation A1: active set = bounds violated by the unconstrained optimum.
import sys; sys.path.insert(0, '/app/remap/src'); import numpy as np, ref_impl as R
_orig = R.solve_projection_coupled
def one_shot(stage, H, B, b):
    if 'bound_lower_ratio' not in stage: return _orig(stage, H, B, b)
    lo, hi = R._stage2_bounds(stage, H)
    st = dict(stage); st.pop('bound_lower_ratio'); st.pop('bound_upper_ratio')
    Yu, Lu, _, _ = _orig(st, H, B, b)
    alo, ahi = Yu < lo, Yu > hi
    Y, lam, D, stat = R._solve_fixed_active(stage, H, B, b, alo, ahi, Yu, Lu.reshape(-1))
    return Y, lam.reshape(4, 3), D, alo.astype(np.int8) - ahi.astype(np.int8)
R.solve_projection_coupled = one_shot
R.main()
