#!/usr/bin/env python3
"""Reproduce verifier-margin measurements from the shipped fixtures.
Uses the shipped reference and the independent dense forward/mixed-difference oracle.
Authoring-only: this file is not copied into either runtime image.
"""
import json, pathlib, sys, numpy as np, math
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests'),str(ROOT/'solution')]
import oracle_forward as O, second_order as SO, reference_solver as R
TH={'state':(3e-7,3e-9),'dual':(3e-6,3e-8),'objective':(3e-7,3e-9),'vjp':(4e-5,4e-7),'hvp':(1e-4,3e-6),'curvature':(3e-6,3e-7),'eigenvalue':(4e-5,4e-7)}
maxes={k:{'max_ratio':0.0,'max_abs_error':0.0,'count':0} for k in TH}
kkt_max=0.0

def rec(k,p,t):
 p=np.asarray(p,float);t=np.asarray(t,float);e=np.abs(p-t);rt,at=TH[k];a=at+rt*np.abs(t);r=e/np.maximum(a,1e-300);z=maxes[k];z['max_ratio']=max(z['max_ratio'],float(np.max(r)));z['max_abs_error']=max(z['max_abs_error'],float(np.max(e)));z['count']+=e.size

def flat(case,row,prefix):
 a=[]
 for z in row['source_'+prefix]:a.extend(z[prefix+'_state'])
 a.extend(z[prefix+'_shape'] for z in row['stage1_shape_'+prefix]);a.extend(z[prefix+'_shape'] for z in row['stage2_shape_'+prefix]);return np.asarray(a,float)

def rdir(n,rng):
 r=rng.normal(size=n);return r/max(1e-15,float(np.max(np.abs(r))))

for cp in sorted((ROOT/'tests/cases').glob('case*.json')):
 case=json.loads(cp.read_text());x=O.base_vector(case);ref=O.solve(case);got=R.solve(case)
 rec('state',got['stage1']['state'],ref['Y1']);rec('state',got['stage2']['state'],ref['Y2']);rec('dual',got['stage1']['dual'],ref['L1']);rec('dual',got['stage2']['dual'],ref['L2'])
 p=float(case['period']);S,e1,e2=O.unpack(case);f0=O.A(case['source']['faces']);B0=O.basis_rows(f0,p);f1=O.adaptive_faces(case['stage1'],e1,p,f0,S);B1=O.basis_rows(f1,p);H1=O.map_state(f0,f1,S,case['stage1']['reconstruction_tau'],p);Y1=np.asarray(got['stage1']['state']);L1=np.asarray(got['stage1']['dual']);f2=O.adaptive_faces(case['stage2'],e2,p,f1,Y1);B2=O.basis_rows(f2,p);H2=O.map_state(f1,f2,Y1,case['stage2']['reconstruction_tau'],p);Y2=np.asarray(got['stage2']['state']);L2=np.asarray(got['stage2']['dual']);kkt_max=max(kkt_max,O.kkt_residual(case['stage1'],H1,B1,Y1,L1,O.rhs(S,B0)),O.kkt_residual(case['stage2'],H2,B2,Y2,L2,O.rhs(Y1,B1)))
 dirs=[O.direction(case,d) for d in case['directions']];rng2=np.random.default_rng(47011+131*int(cp.stem[4:]));rs=[[rdir(len(x),rng2) for _ in range(2)] for __ in dirs];truth=SO.rHd_all(case,x,dirs,rs)
 for pi,(pr,row) in enumerate(zip(case['probes'],got['probes'])):
  rec('objective',row['value'],ref['values'][pi]);g=flat(case,row,'vjp');rng=np.random.default_rng(19001+101*int(cp.stem[4:])+17*pi)
  for _ in range(2):
   r=rdir(len(x),rng);h=4e-6;fd=(O.solve(case,x+h*r)['values'][pi]-O.solve(case,x-h*r)['values'][pi])/(2*h);rec('vjp',g@r,fd)
  hvs=[flat(case,z,'hvp') for z in row['hvp_batch']]
  for j,hv in enumerate(hvs):
   for k,r in enumerate(rs[j]):rec('hvp',r@hv,truth[pi][j][k])
  M=np.array([[0.5*(dirs[i]@hvs[j]+dirs[j]@hvs[i]) for j in range(len(dirs))] for i in range(len(dirs))]);rec('curvature',row['curvature_matrix'],M);rec('eigenvalue',row['min_curvature']['eigenvalue'],np.linalg.eigvalsh(M)[0])
 print(cp.stem,'ok',flush=True)
out={'thresholds':{k:{'relative':v[0],'absolute':v[1]} for k,v in TH.items()},'reference_against_independent_oracle':maxes,'max_kkt_residual':kkt_max,'second_order_steps':[2e-4,1e-4],'notes':'All six seeded hidden cases (generate_hidden_v3.py). HVP truth uses the independent dense scalar oracle and Richardson mixed differences at the listed steps.'}
(ROOT/'authoring/evidence/verification_tolerance_measurements.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
