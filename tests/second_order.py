"""Independent second-order contractions for the sealed verifier.

This module deliberately does not use the reference adjoint.  For each supplied
HVP direction d and concealed probe direction r it evaluates the independent
dense forward oracle at the four corners x +/- a d +/- b r.  That centered
mixed difference gives r^T H d directly from scalar probe values.  Repeating at
half step and Richardson-extrapolating removes the leading O(a^2+b^2) term.

The case generator keeps all derivative perturbations inside one supermesh
overlap topology, so these mixed differences stay on the same smooth branch.
All probe objectives are returned by every forward solve; one set of corner
solves therefore grades every probe at once.
"""
import numpy as np
import oracle_forward as O


def _values(case, x):
    return np.asarray(O.solve(case, x)['values'], dtype=float)


def rHd_all(case, x, dirs, rs_by_dir):
    """Return out[p][j][k] = r^T H_p d_j for all probes.

    dirs[j] is the submitted HVP direction and rs_by_dir[j][k] is a hidden
    verifier direction.  The calculation uses only scalar objective values from
    the independent dense oracle, making it structurally independent of the
    candidate and reference derivative implementations.
    """
    P=len(case['probes'])
    out=[[[] for _ in dirs] for __ in range(P)]
    for j,d in enumerate(dirs):
        d=np.asarray(d,float)
        md=max(1.0,float(np.max(np.abs(d))))
        for r in rs_by_dir[j]:
            r=np.asarray(r,float)
            mr=max(1.0,float(np.max(np.abs(r))))
            vals=[]
            for base in (2.0e-4,1.0e-4):
                a=base/md; b=base/mr
                fpp=_values(case,x+a*d+b*r)
                fpm=_values(case,x+a*d-b*r)
                fmp=_values(case,x-a*d+b*r)
                fmm=_values(case,x-a*d-b*r)
                vals.append((fpp-fpm-fmp+fmm)/(4.0*a*b))
            rich=(4.0*vals[1]-vals[0])/3.0
            for p in range(P): out[p][j].append(float(rich[p]))
    return out
