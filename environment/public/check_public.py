#!/usr/bin/env python3
import json, math, pathlib, subprocess, tempfile
import numpy as np
ROOT=pathlib.Path('/app')
case=json.loads((ROOT/'public/case.json').read_text())
ck=json.loads((ROOT/'public/checkpoints.json').read_text())
BIN=ROOT/'remap/bin/remap'
with tempfile.TemporaryDirectory() as td:
    out=pathlib.Path(td)/'out.json'
    cp=subprocess.run([str(BIN),str(ROOT/'public/case.json'),str(out)],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=15)
    if cp.returncode!=0: raise SystemExit(cp.stderr)
    got=json.loads(out.read_text())
assert got.get('format_version')==12
assert len(got['stage1']['state'])==len(case['stage1']['ids'])
assert len(got['stage2']['state'])==len(case['stage2']['ids'])
assert np.allclose(got['stage1']['state'][0],ck['stage1_first'],rtol=4e-7,atol=4e-9)
assert np.allclose(got['stage2']['state'][0],ck['stage2_first'],rtol=4e-7,atol=4e-9)
assert len(got['probes'])==len(case['probes'])

def flat(row,prefix):
    v=[]
    for z in row['source_'+prefix]: v.extend(z[prefix+'_state'])
    v.extend(z[prefix+'_shape'] for z in row['stage1_shape_'+prefix])
    v.extend(z[prefix+'_shape'] for z in row['stage2_shape_'+prefix])
    return np.asarray(v,float)

def direction(spec):
    n=len(case['source']['state']); n1=len(case['stage1']['eta']); n2=len(case['stage2']['eta']); d=np.zeros(4*n+n1+n2)
    for i,c,v in spec.get('source',[]): d[4*int(i)+int(c)]=v
    for i,v in spec.get('stage1_shape',[]): d[4*n+int(i)]=v
    for i,v in spec.get('stage2_shape',[]): d[4*n+n1+int(i)]=v
    return d

d0=direction(case['directions'][0])
for p,row in enumerate(got['probes']):
    assert row['id']==case['probes'][p]['id']
    assert math.isclose(float(row['value']),ck['probe_values'][p],rel_tol=4e-7,abs_tol=4e-9)
    gd=float(flat(row,'vjp')@d0)
    hd=float(flat(row['hvp_batch'][0],'hvp')@d0)
    assert math.isclose(gd,ck['grad_dot_d0'][p],rel_tol=5e-5,abs_tol=5e-7)
    assert math.isclose(hd,ck['hvp_d0_dot_d0'][p],rel_tol=2e-4,abs_tol=2e-6)
print('public check passed')
