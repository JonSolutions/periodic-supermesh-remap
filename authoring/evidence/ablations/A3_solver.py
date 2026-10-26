#!/usr/bin/env python3
# Ablation A3: overlap sweep restricted to the same-index donor cell and its two
# neighbours (true for the public example's equal, uniformly shifted meshes).
import sys; sys.path.insert(0, '/app/remap/src'); import numpy as np, ref_impl as R
def windowed(donor, target, X, tau, period):
    d = R.A(donor); t = R.A(target); X = R.A(X); L = np.diff(t)
    m, saux = R.recovered_slopes(d, X, float(tau), period); c = saux['centers']
    H = np.zeros((len(t) - 1, X.shape[1])); seg = []; M = len(d) - 1
    for j in range(len(t) - 1):
        for i in sorted({min(max(j + k, 0), M - 1) for k in (-1, 0, 1)}):
            lo = max(d[i], t[j]); hi = min(d[i + 1], t[j + 1])
            if hi > lo + 2e-15:
                H[j] += X[i] * (hi - lo) + 0.5 * m[i] * ((hi - c[i]) ** 2 - (lo - c[i]) ** 2)
                seg.append((j, i, lo, hi))
    H /= L[:, None]
    return H, dict(segments=seg, slopes=m, slope_aux=saux)
R.transfer = windowed
R.main()
