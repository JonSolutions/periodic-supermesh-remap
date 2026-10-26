#!/usr/bin/env python3
"""Hidden-case generator (v3): cover the whole valid input space of OPERATOR.md.

The public example (generate_cases.py, seed 13101) is deliberately tame: equal
cell counts, uniformly shifted meshes, eight isolated active bounds.  Hidden
cases stay inside the same contract but exercise the regimes that contract
allows and the public example does not:

* different cell counts for the source mesh and both stages;
* graded, non-uniform source meshes and irregular monitor-coordinate grids, so
  target cells overlap one, two or several donor cells;
* stronger monitor adaptation and larger state variation;
* dense stage-2 active sets: runs of consecutive bound-active cells (including
  runs that wrap across the periodic seam), cells whose four components are all
  active, and mixed lower/upper activity; the true active set is required to
  differ from the set of bounds violated by the unconstrained optimum.

Every emitted case is validated against the contract's guarantees with margin:
strictly ordered meshes, a fixed monitor-cell branch and overlap topology, and a
strict active set with complementarity margins, all re-checked at every
finite-difference corner the verifier evaluates.
"""
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'authoring' / 'provenance'))
import generate_cases as G  # noqa: E402  (reuses sparse_dir / profile helpers)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REF = _load(ROOT / 'solution' / 'reference_solver.py', '_ref_v3')
sys.path.insert(0, str(ROOT / 'tests'))
ORC = _load(ROOT / 'tests' / 'oracle_forward.py', '_orc_v3')

GEOM_GAP = 1.2e-3      # min distance between any target face and any donor face
ACT_MARGIN = 4e-4      # min |bound multiplier| (stationarity) at active entries
FREE_MARGIN = 2.5e-3   # min relative distance of free entries from both bounds
MIN_MISMATCH = 13      # true active set vs unconstrained violators, in entries


def graded_faces(n, rng, spread):
    w = np.array([math.exp(spread * rng.uniform(-1, 1)) for _ in range(n)])
    w = 0.55 * w / w.mean() + 0.45  # keep every cell at least ~45% of mean size
    f = np.concatenate([[0.0], np.cumsum(w)])
    return f / f[-1]


def irregular_stage(n, rng, tag):
    f = graded_faces(n, rng, 0.7)
    h = 1.0 / n
    eta = np.array([rng.uniform(-0.02 * h, 0.02 * h) for _ in range(n - 1)])
    alpha = np.array([[0.55 + 0.9 * rng.random() for _ in range(4)] for __ in range(n)])
    beta = np.array([[0.12 + 0.3 * rng.random() for _ in range(4)] for __ in range(n)])
    return {
        'ids': [f'{tag}{i:04d}' for i in range(n)],
        'shape_ids': [f'{tag}f{i:04d}' for i in range(1, n)],
        'faces0': f.tolist(),
        'eta': eta.tolist(),
        'monitor_strength': 0.35 + 0.45 * rng.random(),
        'monitor_coeff': [0.24 + 0.12 * rng.random(), 0.17 + 0.10 * rng.random(),
                          0.21 + 0.11 * rng.random(), 0.13 + 0.08 * rng.random()],
        'reconstruction_tau': 0.15 + 0.45 * rng.random(),
        'alpha': alpha.tolist(),
        'beta': beta.tolist(),
    }


def rich_state(faces, rng):
    out = []
    for i in range(len(faces) - 1):
        x = 2 * math.pi * 0.5 * (faces[i] + faces[i + 1])
        out.append([
            1.10 + 0.34 * math.sin(x) + 0.10 * math.sin(3 * x + 0.4) + 0.03 * rng.uniform(-1, 1),
            0.90 + 0.28 * math.cos(2 * x + 0.2) + 0.03 * rng.uniform(-1, 1),
            1.30 + 0.30 * math.sin(3 * x - 0.15) + 0.08 * math.cos(x) + 0.03 * rng.uniform(-1, 1),
            0.80 + 0.26 * math.cos(x - 0.4) + 0.03 * rng.uniform(-1, 1),
        ])
    return out


def stage2_extras(s2, n, rng, template):
    """Copy the stage-2 regularizer construction from the public generator."""
    for key in ('component_coupling', 'edge_metric', 'edge_strength', 'edge_sensitivity',
                'edge_target', 'curvature_metric', 'curvature_strength',
                'curvature_sensitivity', 'curvature_nonlinearity', 'curvature_target'):
        s2[key] = template['stage2'][key]


def _stage_faces(case, which):
    """Physical faces of stage `which` (1 or 2) and its donor faces, via the oracle."""
    period = float(case['period'])
    S, e1, e2 = ORC.unpack(case)
    f0 = ORC.A(case['source']['faces'])
    f1 = ORC.adaptive_faces(case['stage1'], e1, period, f0, S)
    if which == 1:
        return f1, f0
    B1 = ORC.basis_rows(f1, period)
    H1 = ORC.map_state(f0, f1, S, case['stage1']['reconstruction_tau'], period)
    Y1, _ = ORC.project(case['stage1'], H1, B1, ORC.rhs(S, ORC.basis_rows(f0, period)))
    return ORC.adaptive_faces(case['stage2'], e2, period, f1, Y1), f1


def separate_faces(case, which, target_gap):
    """Nudge monitor coordinates until every physical target face is clear of
    every donor face (the map u -> face is strictly increasing)."""
    key = 'stage%d' % which
    for _ in range(80):
        f, donor = _stage_faces(case, which)
        inner = f[1:-1]
        dist = inner[:, None] - donor[None, :]
        k = np.argmin(np.abs(dist), axis=1)
        gap = np.abs(dist[np.arange(len(inner)), k])
        worst = int(np.argmin(gap))
        if gap[worst] >= target_gap:
            return
        f0 = list(case[key]['faces0'])
        side = 1.0 if dist[worst, k[worst]] >= 0 else -1.0
        j = worst + 1
        step = side * 1.6 * target_gap
        lo = f0[j - 1] + 0.3 * (f0[j] - f0[j - 1]); hi = f0[j + 1] - 0.3 * (f0[j + 1] - f0[j])
        f0[j] = min(max(f0[j] + step, lo), hi)
        case[key]['faces0'] = f0
    raise ValueError('could not separate faces')


def geometry_gap(case, x=None):
    period = float(case['period'])
    S, e1, e2 = ORC.unpack(case, x)
    f0 = ORC.A(case['source']['faces'])
    f1 = ORC.adaptive_faces(case['stage1'], e1, period, f0, S)
    B1 = ORC.basis_rows(f1, period)
    H1 = ORC.map_state(f0, f1, S, case['stage1']['reconstruction_tau'], period)
    Y1, _ = ORC.project(case['stage1'], H1, B1, ORC.rhs(S, ORC.basis_rows(f0, period)))
    f2 = ORC.adaptive_faces(case['stage2'], e2, period, f1, Y1)
    gaps = []
    for donor, target in ((f0, f1), (f1, f2)):
        inner_t = target[1:-1]
        gaps.append(float(np.min(np.abs(inner_t[:, None] - donor[None, :]))))
        gaps.append(float(np.min(np.diff(target))))
    return min(gaps)


def stage2_status(case, x=None):
    """Return (Y2, H2, lo, hi, stationarity, active code) from the oracle."""
    period = float(case['period'])
    S, e1, e2 = ORC.unpack(case, x)
    f0 = ORC.A(case['source']['faces']); B0 = ORC.basis_rows(f0, period)
    f1 = ORC.adaptive_faces(case['stage1'], e1, period, f0, S); B1 = ORC.basis_rows(f1, period)
    H1 = ORC.map_state(f0, f1, S, case['stage1']['reconstruction_tau'], period)
    Y1, _ = ORC.project(case['stage1'], H1, B1, ORC.rhs(S, B0))
    f2 = ORC.adaptive_faces(case['stage2'], e2, period, f1, Y1); B2 = ORC.basis_rows(f2, period)
    H2 = ORC.map_state(f1, f2, Y1, case['stage2']['reconstruction_tau'], period)
    st = case['stage2']
    if 'bound_lower_ratio' in st:
        Y2, L2 = ORC.project_coupled(st, H2, B2, ORC.rhs(Y1, B1))
        lo, hi = ORC._stage2_bounds(st, H2)
        stat = ORC._full_stationarity(st, H2, B2, Y2, L2)
    else:
        Y2, L2 = ORC.project_coupled(st, H2, B2, ORC.rhs(Y1, B1))
        lo = hi = stat = None
    code = None
    if lo is not None:
        tol = 1e-9
        code = (np.abs(Y2 - lo) <= tol * np.abs(lo)).astype(np.int8) - \
               (np.abs(Y2 - hi) <= tol * np.abs(hi)).astype(np.int8)
    return Y2, H2, lo, hi, stat, code


def choose_bounds(case, rng, n):
    tmp = json.loads(json.dumps(case))
    tmp['stage2'].pop('bound_lower_ratio', None); tmp['stage2'].pop('bound_upper_ratio', None)
    ORC._WARM.clear()
    Yu, Hu, *_ = stage2_status(tmp)
    ratio = Yu / Hu
    lo = np.full((n, 4), 0.50); hi = np.full((n, 4), 1.60)
    # Run 1: 3-5 consecutive cells wrapping across the seam, one component, upper.
    c = rng.randrange(4); L = rng.randint(3, 5); start = n - rng.randint(1, L - 1)
    for k in range(L):
        t = (start + k) % n
        hi[t, c] = ratio[t, c] - (0.004 + 0.012 * rng.random())
    # Run 2: 3-5 consecutive interior cells, another component, lower.
    c2 = (c + 1 + rng.randrange(3)) % 4; L2 = rng.randint(3, 5); s2 = rng.randrange(n // 3, n // 2)
    for k in range(L2):
        t = (s2 + k) % n
        lo[t, c2] = ratio[t, c2] + (0.004 + 0.012 * rng.random())
    # One cell with all four components active, alternating sides.
    t = rng.randrange(2 * n // 3, n - 2)
    for cc in range(4):
        if cc % 2 == 0: lo[t, cc] = ratio[t, cc] + 0.006 + 0.01 * rng.random()
        else: hi[t, cc] = ratio[t, cc] - 0.006 - 0.01 * rng.random()
    # Scattered extra actives (~6% of entries), mixed sides.
    for _ in range(max(8, (4 * n) // 9)):
        t = rng.randrange(n); cc = rng.randrange(4)
        if rng.random() < 0.5: lo[t, cc] = max(lo[t, cc], ratio[t, cc] + 0.004 + 0.01 * rng.random())
        else: hi[t, cc] = min(hi[t, cc], ratio[t, cc] - 0.004 - 0.01 * rng.random())
    # Decoys: many small-margin violations of the unconstrained optimum.  Once
    # the clustered bounds above redistribute the correction through the
    # conserved moments and the edge/curvature couplings, a good fraction of
    # these end up satisfied, so the true active set cannot be read off the
    # unconstrained solve.
    for _ in range((4 * n) // 4):
        t = rng.randrange(n); cc = rng.randrange(4)
        if rng.random() < 0.5: lo[t, cc] = max(lo[t, cc], ratio[t, cc] + 0.0006 + 0.0025 * rng.random())
        else: hi[t, cc] = min(hi[t, cc], ratio[t, cc] - 0.0006 - 0.0025 * rng.random())
    bad = lo >= hi - 0.02
    lo[bad] = np.minimum(lo[bad], ratio[bad] - 0.05); hi[bad] = np.maximum(hi[bad], ratio[bad] + 0.05)
    return lo, hi, (Yu < lo * Hu) | (Yu > hi * Hu)


def enforce_margins(case, n, rounds=14):
    """Push near-degenerate entries to be clearly active or clearly free."""
    st = case['stage2']
    for _ in range(rounds):
        ORC._WARM.clear()
        Y2, H2, lo, hi, stat, code = stage2_status(case)
        lor = np.asarray(st['bound_lower_ratio']); hir = np.asarray(st['bound_upper_ratio'])
        scale = max(1e-12, float(np.max(np.abs(stat[code == 0])))) if np.any(code == 0) else 1.0
        changed = False
        r = Y2 / H2
        for t in range(n):
            for c in range(4):
                if code[t, c] == 1 and stat[t, c] < ACT_MARGIN:          # weak lower-active
                    lor[t, c] += 0.004; changed = True
                elif code[t, c] == -1 and -stat[t, c] < ACT_MARGIN:      # weak upper-active
                    hir[t, c] -= 0.004; changed = True
                elif code[t, c] == 0:
                    if (r[t, c] - lor[t, c]) / lor[t, c] < FREE_MARGIN:
                        lor[t, c] = r[t, c] / (1 + 4 * FREE_MARGIN); changed = True
                    if (hir[t, c] - r[t, c]) / hir[t, c] < FREE_MARGIN:
                        hir[t, c] = r[t, c] / (1 - 4 * FREE_MARGIN); changed = True
        st['bound_lower_ratio'] = lor.tolist(); st['bound_upper_ratio'] = hir.tolist()
        if not changed:
            return code
    raise RuntimeError('could not enforce complementarity margins')


def verifier_corners(case, stem_index):
    """Replicate the verifier's concealed directions and yield every corner x."""
    x = ORC.base_vector(case); n = len(x)
    dirs = [ORC.direction(case, d) for d in case['directions']]
    rng2 = np.random.default_rng(47011 + 131 * stem_index)

    def rdir(rng):
        r = rng.normal(size=n); r /= max(1e-15, np.max(np.abs(r))); return r
    rs_by_dir = [[rdir(rng2) for _ in range(2)] for _ in dirs]
    for j, d in enumerate(dirs):
        md = max(1.0, float(np.max(np.abs(d))))
        for r in rs_by_dir[j]:
            mr = max(1.0, float(np.max(np.abs(r))))
            for base in (2.0e-4, 1.0e-4):
                a = base / md; b = base / mr
                for sa in (1, -1):
                    for sb in (1, -1):
                        yield x + sa * a * d + sb * b * r
    for p in range(len(case['probes'])):
        rng = np.random.default_rng(19001 + 101 * stem_index + 17 * p)
        for _ in range(2):
            r = rdir(rng)
            for s in (1, -1):
                yield x + s * 4e-6 * r
    # hvp_step perturbations a candidate may legitimately use
    step = float(case['hvp_step'])
    for d in dirs:
        md = max(1.0, float(np.max(np.abs(d))))
        for s in (1, -1, 0.5, -0.5):
            yield x + s * step / md * d


def make_hidden(seed, n0, n1, n2, nprobe, ndir, stem_index):
    rng = random.Random(seed)
    template = G.make(seed, n2, nprobe, ndir)  # stage-2 regularizers sized for n2
    sf = graded_faces(n0, rng, 0.8)
    case = {
        'format_version': 12,
        'period': 1.0,
        'source': {'ids': [f's{i:04d}' for i in range(n0)], 'faces': sf.tolist(),
                   'state': rich_state(sf, rng)},
        'stage1': irregular_stage(n1, rng, 'm'),
        'stage2': irregular_stage(n2, rng, 't'),
        'hvp_step': 3e-5,
    }
    stage2_extras(case['stage2'], n2, rng, template)
    probes = []
    for p in range(nprobe):
        probes.append({
            'id': f'p{p:02d}',
            'final_scale': rng.uniform(0.7, 1.25),
            'final_weight': [[0.65 + 0.7 * rng.random() for _ in range(4)] for __ in range(n2)],
            'final_reference': G.profile(n2, 0.25 * p, 0.015 * (p - 1), 0.12 + 0.01 * p).tolist(),
            'stage1_scale': rng.uniform(0.35, 0.75),
            'stage1_weight': [[0.55 + 0.7 * rng.random() for _ in range(4)] for __ in range(n1)],
            'stage1_reference': G.profile(n1, -0.18 * p, -0.01 * (p - 1), 0.1 + 0.008 * p).tolist(),
            'mesh1_scale': rng.uniform(0.08, 0.18),
            'mesh1_weight': [0.7 + 0.6 * rng.random() for _ in range(n1 - 1)],
            'mesh2_scale': rng.uniform(0.08, 0.18),
            'mesh2_weight': [0.7 + 0.6 * rng.random() for _ in range(n2 - 1)],
        })
    case['probes'] = probes
    case['directions'] = [mixed_dir(n0, n1, n2, rng, j) for j in range(ndir)]

    separate_faces(case, 1, 1.5 * GEOM_GAP)
    separate_faces(case, 2, 1.5 * GEOM_GAP)
    if geometry_gap(case) < GEOM_GAP:
        raise ValueError('geometry gap too small')
    lo, hi, naive = choose_bounds(case, rng, n2)
    case['stage2']['bound_lower_ratio'] = lo.tolist(); case['stage2']['bound_upper_ratio'] = hi.tolist()
    code = enforce_margins(case, n2)
    active = code != 0
    if int(active.sum()) < max(12, n2 // 3):
        raise ValueError(f'active set too small: {int(active.sum())}')
    if not (active.all(axis=1).any()):
        raise ValueError('no fully active cell survived')
    # Recompute the unconstrained violators against the final bounds.
    tmp = json.loads(json.dumps(case)); tmp['stage2'].pop('bound_lower_ratio'); tmp['stage2'].pop('bound_upper_ratio')
    ORC._WARM.clear()
    Yu, Hu, *_ = stage2_status(tmp)
    lor = np.asarray(case['stage2']['bound_lower_ratio']); hir = np.asarray(case['stage2']['bound_upper_ratio'])
    naive = (Yu < lor * Hu) | (Yu > hir * Hu)
    if int(np.sum(naive != active)) < MIN_MISMATCH:
        raise ValueError(f'active set too predictable: mismatch {int(np.sum(naive != active))}')
    # Branch stability at every verifier corner.
    ORC._WARM.clear()
    base_gap = geometry_gap(case)
    for xc in verifier_corners(case, stem_index):
        if geometry_gap(case, xc) < 0.5 * base_gap:
            raise ValueError('geometry branch unstable at a verifier corner')
        _, _, _, _, stat_c, code_c = stage2_status(case, xc)
        if not np.array_equal(code_c, code):
            raise ValueError('active set changes at a verifier corner')
    info = dict(n=(n0, n1, n2), active=int(active.sum()), entries=4 * n2,
                full_cells=int(active.all(axis=1).sum()),
                naive_mismatch=int(np.sum(naive != active)), gap=base_gap)
    return case, info


def mixed_dir(n0, n1, n2, rng, idx):
    def combine(rows, keylen):
        d = {}
        for row in rows:
            key = tuple(row[:keylen]); d[key] = d.get(key, 0.0) + float(row[keylen])
        return [list(k) + [v] for k, v in sorted(d.items()) if abs(v) > 1e-14]
    src = [[rng.randrange(n0), rng.randrange(4), rng.uniform(-1, 1)] for _ in range(max(12, n0 // 3))]
    s1 = [[rng.randrange(n1 - 1), rng.uniform(-1, 1)] for _ in range(max(8, n1 // 5))]
    s2 = [[rng.randrange(n2 - 1), rng.uniform(-1, 1)] for _ in range(max(8, n2 // 5))]
    return {'id': f'd{idx:02d}', 'source': combine(src, 2), 'stage1_shape': combine(s1, 1),
            'stage2_shape': combine(s2, 1)}


SPECS = [  # (n_source, n_stage1, n_stage2, probes, directions)
    (30, 24, 36, 3, 6),
    (40, 52, 40, 3, 7),
    (26, 38, 44, 4, 7),
    (48, 34, 40, 3, 8),
    (36, 46, 52, 4, 8),
    (56, 30, 48, 3, 7),
]


def main():
    """Resumable: cases already accepted (recorded in the report) are kept."""
    out = ROOT / 'tests' / 'cases'
    rep_path = ROOT / 'authoring' / 'evidence' / 'hidden_case_report.json'
    report = json.loads(rep_path.read_text()) if rep_path.exists() else []
    report = [r for r in report if r.get('min_mismatch') == MIN_MISMATCH
              and (out / f"{r['case']}.json").exists()]
    done = {r['case'] for r in report}
    for f in out.glob('case*.json'):
        if f.stem not in done:
            f.unlink()
    for k, (n0, n1, n2, npb, nd) in enumerate(SPECS, 1):
        if f'case{k}' in done:
            continue
        for attempt in range(400):
            seed = 23000 + 97 * k + attempt
            try:
                case, info = make_hidden(seed, n0, n1, n2, npb, nd, k)
            except (ValueError, RuntimeError) as exc:
                print(f'case{k} seed {seed}: rejected ({exc})', flush=True)
                continue
            (out / f'case{k}.json').write_text(json.dumps(case, separators=(',', ':')) + '\n')
            info.update(case=f'case{k}', seed=seed, min_mismatch=MIN_MISMATCH)
            report.append(info)
            rep_path.write_text(json.dumps(sorted(report, key=lambda r: r['case']), indent=1) + '\n')
            print(f'case{k}: {info}', flush=True)
            break
        else:
            raise SystemExit(f'case{k}: no valid seed found')


if __name__ == '__main__':
    main()
