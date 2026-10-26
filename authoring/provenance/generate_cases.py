#!/usr/bin/env python3
import json, math, random
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def source_faces(n):
    return np.linspace(0.0,1.0,n+1)


def stage_mesh(n,shift_sign,rng,tag):
    h=1.0/n
    f=np.linspace(0.0,1.0,n+1)
    
    # Keep the stored interior faces strictly apart from the fixed source mesh
    # and from the other moved mesh under every finite-difference perturbation.
    shifts = np.full(n-1, shift_sign*0.22*h)
    f[1:-1] += shifts
    eta=np.array([rng.uniform(-0.018*h,0.018*h) for _ in range(n-1)])

    alpha=np.array([[0.75+0.45*rng.random() for _ in range(4)] for __ in range(n)])
    beta=np.array([[0.18+0.18*rng.random() for _ in range(4)] for __ in range(n)])
    return {
        'ids':[f'{tag}{i:04d}' for i in range(n)],
        'shape_ids':[f'{tag}f{i:04d}' for i in range(1,n)],
        # faces0 + eta live in normalized monitor coordinates; physical faces
        # are recovered by inverting a donor-state equidistribution map.
        'faces0':f.tolist(),
        'eta':eta.tolist(),
        'monitor_strength':0.14 + 0.05*rng.random(),
        'monitor_coeff':[0.24+0.12*rng.random(),0.17+0.10*rng.random(),0.21+0.11*rng.random(),0.13+0.08*rng.random()],
        # Global periodic slope recovery used by the conservative PLM donor.
        'reconstruction_tau':0.22 + 0.20*rng.random(),
        'alpha':alpha.tolist(),
        'beta':beta.tolist(),
    }


def make_state(n,rng):
    out=[]
    for i in range(n):
        x=2*math.pi*(i+0.5)/n
        out.append([
            1.10+0.16*math.sin(x)+0.018*rng.uniform(-1,1),
            0.86+0.12*math.cos(2*x+0.2)+0.015*rng.uniform(-1,1),
            1.28+0.13*math.sin(3*x-0.15)+0.018*rng.uniform(-1,1),
            0.72+0.10*math.cos(x-0.4)+0.014*rng.uniform(-1,1),
        ])
    return out


def sparse_dir(n,rng,idx):
    src=[]
    for _ in range(max(12,n//4)):
        src.append([rng.randrange(n),rng.randrange(4),rng.uniform(-1,1)])
    s1=[[rng.randrange(n-1),rng.uniform(-1,1)] for _ in range(max(8,n//6))]
    s2=[[rng.randrange(n-1),rng.uniform(-1,1)] for _ in range(max(8,n//6))]
    
    def combine(rows,keylen):
        d={}
        for row in rows:
            key=tuple(row[:keylen]); d[key]=d.get(key,0.0)+float(row[keylen])
        return [list(k)+[v] for k,v in sorted(d.items()) if abs(v)>1e-14]
    return {'id':f'd{idx:02d}','source':combine(src,2),'stage1_shape':combine(s1,1),'stage2_shape':combine(s2,1)}


def profile(n,phase,offset,amp):
    a=np.empty((n,4))
    for i in range(n):
        x=2*math.pi*(i+0.5)/n
        a[i]=[
            1.08+offset+amp*math.sin(x+phase),
            0.84+0.6*offset+0.8*amp*math.cos(2*x-0.3+phase),
            1.25-0.3*offset+0.7*amp*math.sin(3*x+0.1-phase),
            0.70+0.2*offset+0.55*amp*math.cos(x+0.5*phase),
        ]
    return a


def make(seed,n,nprobe,ndir):
    rng=random.Random(seed)
    sf=source_faces(n)
    state=make_state(n,rng)
    s1=stage_mesh(n,+1,rng,'m')
    s2=stage_mesh(n,-1,rng,'t')
    # The four component penalties are coupled at stage 2. Each cell matrix
    # is an independently generated Gram matrix, so PSD is guaranteed by
    # construction rather than by assuming a matrix element sign.
    base=np.array([[1.0,0.65,-0.55,0.25],[-0.4,1.25,0.45,-0.75],
                   [0.6,-0.4,1.1,0.65],[0.7,0.55,-0.3,1.0]])
    mixing=[]
    for t in range(n):
        scale=2.0+1.5*rng.random()
        A=base+np.array([[rng.uniform(-0.12,0.12) for _ in range(4)] for __ in range(4)])
        mixing.append((scale*(A.T@A)).tolist())
    s2['component_coupling']=mixing
    # Periodic edges are independently seeded dense PSD 4-by-4 metrics.
    # Nonconstant forcing means even the transported H2 is not stationary,
    # so fixed-weight or block-local surrogates fail on ordinary cases.
    edge_base=np.array([[1.0,0.30,-0.5,0.12],[-0.25,1.1,0.30,-0.12],
                        [0.45,-0.2,0.85,0.50],[0.20,0.35,-0.15,1.15]])
    edge_metric=[]
    edge_target=[]
    edge_strength=[]
    edge_sensitivity=[]
    for t in range(n):
        A=edge_base+np.array([[rng.uniform(-0.13,0.13) for _ in range(4)] for __ in range(4)])
        edge_metric.append((A.T@A).tolist())
        edge_strength.append(7.0+5.0*rng.random())
        edge_sensitivity.append(0.8+1.2*rng.random())
        # Alternating and incommensurate short-scale edge targets expose the
        # dependence on both neighbors even for very smooth source states.
        edge_target.append([0.040*math.sin(2*math.pi*(7*t+3*c)/n+0.15*c)
                            +0.017*((-1)**(t+c)) +rng.uniform(-0.009,0.009)
                            for c in range(4)])
    s2.update(edge_metric=edge_metric,edge_strength=edge_strength,
              edge_sensitivity=edge_sensitivity,edge_target=edge_target)

    # A second, genuinely nonlocal correction regularizer acts on periodic
    # three-cell second differences of the correction field.  Its coefficient
    # depends on both adjacent transported states and three neighboring cell
    # lengths, and the quartic term makes the stage-2 KKT Hessian
    # solution-dependent.  This is the main long-horizon interaction: correct
    # derivatives must pass through a cyclic block-pentadiagonal nonlinear KKT
    # system rather than a nearest-neighbor quadratic surrogate.
    curv_base=np.array([[1.05,-0.20,0.42,0.15],[0.35,0.92,-0.18,0.48],
                        [-0.28,0.40,1.10,0.22],[0.18,-0.32,0.36,0.95]])
    curvature_metric=[]
    curvature_target=[]
    curvature_strength=[]
    curvature_sensitivity=[]
    curvature_nonlinearity=[]
    for t in range(n):
        A=curv_base+np.array([[rng.uniform(-0.12,0.12) for _ in range(4)] for __ in range(4)])
        curvature_metric.append((A.T@A).tolist())
        curvature_strength.append(4.0+3.5*rng.random())
        curvature_sensitivity.append(0.55+0.95*rng.random())
        curvature_nonlinearity.append(1.2+1.6*rng.random())
        curvature_target.append([0.026*math.sin(2*math.pi*(11*t+5*c)/n+0.19*c)
                                 +0.011*math.cos(2*math.pi*(3*t+2*c)/n-0.11*c)
                                 +rng.uniform(-0.006,0.006)
                                 for c in range(4)])
    s2.update(curvature_metric=curvature_metric,
              curvature_strength=curvature_strength,
              curvature_sensitivity=curvature_sensitivity,
              curvature_nonlinearity=curvature_nonlinearity,
              curvature_target=curvature_target)
    # State-relative monotonicity box for the final correction.  Ratios are
    # populated after the unconstrained bootstrap solve below so every seeded
    # case is feasible while still carrying a strict, nontrivial active set.
    s2['bound_lower_ratio']=(np.full((n,4),0.58)).tolist()
    s2['bound_upper_ratio']=(np.full((n,4),1.48)).tolist()
    probes=[]
    for p in range(nprobe):
        fw=np.array([[0.65+0.7*rng.random() for _ in range(4)] for __ in range(n)])
        sw=np.array([[0.55+0.7*rng.random() for _ in range(4)] for __ in range(n)])
        m1=np.array([0.7+0.6*rng.random() for _ in range(n-1)])
        m2=np.array([0.7+0.6*rng.random() for _ in range(n-1)])
        probes.append({
            'id':f'p{p:02d}',
            'final_scale':rng.uniform(0.7,1.25),
            'final_weight':fw.tolist(),
            'final_reference':profile(n,0.25*p,0.015*(p-1),0.085+0.008*p).tolist(),
            'stage1_scale':rng.uniform(0.35,0.75),
            'stage1_weight':sw.tolist(),
            'stage1_reference':profile(n,-0.18*p,-0.01*(p-1),0.075+0.006*p).tolist(),
            'mesh1_scale':rng.uniform(0.08,0.18),
            'mesh1_weight':m1.tolist(),
            'mesh2_scale':rng.uniform(0.08,0.18),
            'mesh2_weight':m2.tolist(),
        })
    directions=[sparse_dir(n,rng,j) for j in range(ndir)]
    case={
        'format_version':12,
        'period':1.0,
        'source':{'ids':[f's{i:04d}' for i in range(n)],'faces':sf.tolist(),'state':state},
        'stage1':s1,
        'stage2':s2,
        'probes':probes,
        'directions':directions,
        'hvp_step':3e-5,
    }
    # Bootstrap with wide bounds, then tighten a small, spatially separated set
    # past the unconstrained optimum. The final active-set solve stays feasible
    # because only a few coordinates are clipped and the twelve moments retain
    # many free degrees of freedom.
    import importlib.util
    rp=ROOT/'solution/reference_solver.py'
    spec=importlib.util.spec_from_file_location('_psr_ref',rp); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    # Hide bounds to get the smooth unconstrained optimum.
    tmp=json.loads(json.dumps(case)); tmp['stage2'].pop('bound_lower_ratio');tmp['stage2'].pop('bound_upper_ratio')
    F=mod.forward(tmp); H=F['H2']; Y=F['Y2']; ratio=Y/H
    lo=np.full((n,4),0.58);hi=np.full((n,4),1.48)
    used=set()
    # Two forced bounds per component, with alternating lower/upper direction.
    for c in range(4):
        order=np.argsort(-np.abs(ratio[:,c]-1.0))
        picked=[]
        for t in order:
            if all(min((int(t)-u)%n,(u-int(t))%n)>=3 for u in used):
                picked.append(int(t));used.add(int(t))
                if len(picked)==2: break
        for k,t in enumerate(picked):
            r=float(ratio[t,c]); margin=0.006+0.0015*((seed+c+k)%3)
            if (k+c)%2==0:
                # upper active: require slightly less than unconstrained value
                hi[t,c]=max(0.62,r-margin)
            else:
                # lower active: require slightly more than unconstrained value
                lo[t,c]=min(1.42,r+margin)
    case['stage2']['bound_lower_ratio']=lo.tolist();case['stage2']['bound_upper_ratio']=hi.tolist()
    # Validate and require a strict branch before emitting the case.
    F2=mod.forward(case); code=F2['D2'][1] if isinstance(F2['D2'],tuple) else np.zeros_like(F2['Y2'],dtype=np.int8)
    if np.count_nonzero(code)<4:
        raise RuntimeError(f'generated weak active set: {np.count_nonzero(code)}')
    return case


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,separators=(',',':'))+'\n')


def main():
    dump(ROOT/'environment/public/case.json',make(13101,20,2,4))
    # Hidden cases are produced by generate_hidden_v3.py (they cover the full
    # valid input space; this module only produces the tame public example).

if __name__=='__main__': main()
