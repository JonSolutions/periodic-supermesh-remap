import ctypes
import json
import math
import os
import resource
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

# Pin BLAS/OpenMP to one thread before NumPy loads so the ground-truth linear
# algebra is deterministic run to run.
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import pytest
import oracle_forward as O
import second_order as SO

CASES=sorted(Path('/tests/cases').glob('case*.json'))
BIN=Path('/app/remap/bin/remap')
RUNROOT=Path('/run/candidate')
NOBODY=65534
_HARDENED=False


def close(a,b,rtol,atol):
    return np.allclose(np.asarray(a,float),np.asarray(b,float),rtol=rtol,atol=atol)


def flatten_block(case,row,prefix):
    n=len(case['source']['state']); n1=len(case['stage1']['eta']); n2=len(case['stage2']['eta'])
    s=row['source_'+prefix]; a=row['stage1_shape_'+prefix]; b=row['stage2_shape_'+prefix]
    assert len(s)==n and len(a)==n1 and len(b)==n2
    v=[]
    for i,z in enumerate(s):
        assert set(z)=={'id',prefix+'_state'}
        assert z['id']==case['source']['ids'][i]
        q=z[prefix+'_state']; assert len(q)==4; v.extend(map(float,q))
    for i,z in enumerate(a):
        assert set(z)=={'id',prefix+'_shape'}
        assert z['id']==case['stage1']['shape_ids'][i]; v.append(float(z[prefix+'_shape']))
    for i,z in enumerate(b):
        assert set(z)=={'id',prefix+'_shape'}
        assert z['id']==case['stage2']['shape_ids'][i]; v.append(float(z[prefix+'_shape']))
    v=np.asarray(v,float); assert np.all(np.isfinite(v)); return v


def _harden_artifact():
    global _HARDENED
    if _HARDENED: return
    assert BIN.is_file(), 'missing executable /app/remap/bin/remap'
    for root,dirs,files in os.walk('/app/remap'):
        for d in dirs:
            try: os.chmod(os.path.join(root,d),0o555)
            except OSError: pass
        for f in files:
            p=os.path.join(root,f)
            try: os.chmod(p,0o444)
            except OSError: pass
    os.chmod('/app/remap',0o555)
    os.chmod(BIN,0o555)
    _HARDENED=True


def _drop_privileges():
    libc=ctypes.CDLL(None)
    PR_SET_NO_NEW_PRIVS=38
    if libc.prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)!=0:
        os._exit(126)
    os.setgroups([])
    os.setgid(NOBODY)
    os.setuid(NOBODY)
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_NOFILE,(64,64))
    resource.setrlimit(resource.RLIMIT_NPROC,(32,32))
    resource.setrlimit(resource.RLIMIT_FSIZE,(128*1024*1024,128*1024*1024))
    resource.setrlimit(resource.RLIMIT_CPU,(14,14))
    # 3 GiB address-space ceiling, below the verifier container limit.
    resource.setrlimit(resource.RLIMIT_AS,(3*1024**3,3*1024**3))


def run_candidate(case_path):
    _harden_artifact()
    work=Path(tempfile.mkdtemp(prefix='run-',dir=RUNROOT))
    try:
        os.chown(work,NOBODY,NOBODY); os.chmod(work,0o700)
        inp=work/'input.json'; out=work/'output.json'
        shutil.copyfile(case_path,inp); os.chmod(inp,0o444)
        env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':str(work),'TMPDIR':str(work),'LANG':'C.UTF-8',
             'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
        proc=subprocess.Popen([str(BIN),str(inp),str(out)],cwd=work,env=env,
                              stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                              start_new_session=True,preexec_fn=_drop_privileges)
        try:
            rc=proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(timeout=2)
            raise AssertionError('candidate exceeded 15-second invocation limit')
        finally:
            # Kill any descendants that deliberately outlived the main process.
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
        assert rc==0, f'candidate exited with status {rc}'
        assert out.is_file() and out.stat().st_size>20
        assert out.stat().st_size < 128*1024*1024
        return json.loads(out.read_text())
    finally:
        shutil.rmtree(work,ignore_errors=True)


def oracle_J(case,x,p): return O.solve(case,x)['values'][p]


def random_dir(n,rng):
    r=rng.normal(size=n); r/=max(1e-15,np.max(np.abs(r))); return r


def check_candidate_kkt(case,got):
    period=float(case['period']); S,e1,e2=O.unpack(case)
    f0=O.A(case['source']['faces']); B0=O.basis_rows(f0,period)
    f1=O.adaptive_faces(case['stage1'],e1,period,f0,S); B1=O.basis_rows(f1,period)
    H1=O.map_state(f0,f1,S,case['stage1']['reconstruction_tau'],period); Y1=np.asarray(got['stage1']['state'],float); L1=np.asarray(got['stage1']['dual'],float)
    assert np.min(Y1)>0
    assert O.kkt_residual(case['stage1'],H1,B1,Y1,L1,O.rhs(S,B0)) < 3e-7
    f2=O.adaptive_faces(case['stage2'],e2,period,f1,Y1); B2=O.basis_rows(f2,period)
    H2=O.map_state(f1,f2,Y1,case['stage2']['reconstruction_tau'],period); Y2=np.asarray(got['stage2']['state'],float); L2=np.asarray(got['stage2']['dual'],float)
    assert np.min(Y2)>0
    assert O.kkt_residual(case['stage2'],H2,B2,Y2,L2,O.rhs(Y1,B1)) < 3e-7


@pytest.mark.parametrize('case_path',CASES,ids=lambda p:p.stem)
def test_case(case_path):
    case=json.loads(case_path.read_text()); got=run_candidate(case_path); ref=O.solve(case)
    assert got.get('format_version')==12
    assert set(got)=={'format_version','stage1','stage2','probes'}
    assert set(got['stage1'])=={'state','dual'} and set(got['stage2'])=={'state','dual'}
    assert close(got['stage1']['state'],ref['Y1'],3e-7,3e-9)
    assert close(got['stage1']['dual'],ref['L1'],3e-6,3e-8)
    assert close(got['stage2']['state'],ref['Y2'],3e-7,3e-9)
    assert close(got['stage2']['dual'],ref['L2'],3e-6,3e-8)
    check_candidate_kkt(case,got)
    assert len(got['probes'])==len(case['probes'])
    x=O.base_vector(case); n=len(x); dirs=[O.direction(case,d) for d in case['directions']]
    rng2=np.random.default_rng(47011+131*int(case_path.stem[4:]))
    rs_by_dir=[[random_dir(n,rng2) for _ in range(2)] for _ in dirs]
    second_truth=SO.rHd_all(case,x,dirs,rs_by_dir)
    for p,(pr,gr) in enumerate(zip(case['probes'],got['probes'])):
        assert set(gr)=={'id','value','source_vjp','stage1_shape_vjp','stage2_shape_vjp','hvp_batch','curvature_matrix','min_curvature'}
        assert gr['id']==pr['id']
        assert math.isfinite(float(gr['value']))
        assert math.isclose(float(gr['value']),ref['values'][p],rel_tol=3e-7,abs_tol=3e-9)
        g=flatten_block(case,gr,'vjp')
        rng=np.random.default_rng(19001+101*int(case_path.stem[4:])+17*p)
        for _ in range(2):
            r=random_dir(n,rng); h=4e-6
            fd=(oracle_J(case,x+h*r,p)-oracle_J(case,x-h*r,p))/(2*h)
            pred=float(g@r)
            assert math.isclose(pred,fd,rel_tol=4e-5,abs_tol=4e-7),(pred,fd)
        batch=gr['hvp_batch']; assert len(batch)==len(dirs)
        hvec=[]
        for j,(dsp,br) in enumerate(zip(case['directions'],batch)):
            assert set(br)=={'id','source_hvp','stage1_shape_hvp','stage2_shape_hvp'}
            assert br['id']==dsp['id']
            hv=flatten_block(case,br,'hvp'); hvec.append(hv)
        # Draw two hidden probe vectors per direction and grade every reported
        # HVP against an independent Richardson mixed-direction second derivative.
        # The 1e-4 relative band with a small absolute floor leaves numerical margin
        # while rejecting coarse finite-difference or partial-adjoint products whose
        # errors exceed the stated tolerance.
        gt=second_truth[p]
        for j in range(len(dirs)):
            for k,r in enumerate(rs_by_dir[j]):
                pred=float(r@hvec[j]); truth=float(gt[j][k])
                assert math.isclose(pred,truth,rel_tol=1e-4,abs_tol=3e-6),(j,k,pred,truth)
        D=len(dirs); M=np.empty((D,D))
        for i in range(D):
            for j in range(D): M[i,j]=0.5*(dirs[i]@hvec[j]+dirs[j]@hvec[i])
        assert close(gr['curvature_matrix'],M,3e-6,3e-7)
        cm=np.asarray(gr['curvature_matrix'],float); assert close(cm,cm.T,1e-10,1e-10)
        ev=gr['min_curvature']; assert set(ev)=={'eigenvalue','eigenvector'}
        lam=float(ev['eigenvalue']); v=np.asarray(ev['eigenvector'],float)
        assert len(v)==D and np.all(np.isfinite(v)) and math.isfinite(lam)
        assert math.isclose(float(np.linalg.norm(v)),1.0,rel_tol=3e-6,abs_tol=3e-6)
        assert np.linalg.norm(cm@v-lam*v,np.inf) <= 4e-5*max(1.0,abs(lam))
        true=np.linalg.eigvalsh(cm)[0]
        assert math.isclose(lam,float(true),rel_tol=4e-5,abs_tol=4e-7)
        for z in v:
            if abs(z)>1e-12:
                assert z>0; break
