#!/usr/bin/env python3
import os
# Pin BLAS/OpenMP to a single thread before NumPy loads. The grader runs this
# under a low RLIMIT_NPROC, and on a many-core host a multithreaded BLAS would
# try to spawn more worker threads than that cap allows and abort on the first
# linear-algebra call. One thread keeps the work inside the process limit and
# is deterministic; the numerics here are tiny, so there is no speed cost.
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json, math, sys
from pathlib import Path
import numpy as np


def A(x): return np.asarray(x,dtype=np.float64)


def fixed_basis(f,period):
    f=A(f); k=2*math.pi/period; l=f[:-1]; r=f[1:]
    return np.column_stack((r-l,(np.sin(k*r)-np.sin(k*l))/k,(np.cos(k*l)-np.cos(k*r))/k))


def adaptive_mesh(stage,eta,period,donor_faces,donor_state):
    """Invert a donor-state monitor coordinate to obtain the physical target mesh."""
    d=A(donor_faces); X=A(donor_state); base=A(stage['faces0']); e=A(eta)
    u=base.copy(); u[1:-1]+=e; u[0]=0.0; u[-1]=period
    if np.min(np.diff(u))<=0: raise RuntimeError('monitor coordinates not ordered')
    coeff=A(stage['monitor_coeff']); strength=float(stage['monitor_strength'])
    rho=np.exp(strength*(X@coeff))
    q=rho*np.diff(d); cum=np.r_[0.0,np.cumsum(q)]; Q=float(cum[-1])
    f=np.empty_like(u); f[0]=0.0; f[-1]=period; cells=[]
    for j in range(1,len(u)-1):
        y=(u[j]/period)*Q
        i=int(np.searchsorted(cum,y,side='right')-1); i=max(0,min(i,len(rho)-1))
        f[j]=d[i]+(y-cum[i])/rho[i]; cells.append(i)
    if np.min(np.diff(f))<=0: raise RuntimeError('adaptive physical mesh not ordered')
    return f,fixed_basis(f,period),dict(u=u,rho=rho,q=q,cum=cum,Q=Q,cells=np.asarray(cells,dtype=int))


def adaptive_mesh_reverse(stage,eta,period,donor_faces,donor_state,aux,gfaces):
    """Reverse the locally fixed monitor-cell branch used by adaptive_mesh."""
    d=A(donor_faces); X=A(donor_state); rho=aux['rho']; q=aux['q']; cum=aux['cum']; Q=aux['Q']; u=aux['u']; cells=aux['cells']
    gd=np.zeros_like(d); gX=np.zeros_like(X); gu=np.zeros_like(u); gr=np.zeros_like(rho); gq=np.zeros_like(q)
    gf=A(gfaces)
    for jj,gx in enumerate(gf,1):
        i=int(cells[jj-1]); a=u[jj]/period; N=a*Q-cum[i]
        gd[i]+=gx
        gN=gx/rho[i]
        gr[i]+=-gx*N/(rho[i]*rho[i])
        gu[jj]+=gN*Q/period
        gQ=gN*a
        gq+=gQ
        if i: gq[:i]-=gN
    L=np.diff(d)
    gr+=gq*L
    gL=gq*rho
    gd[:-1]-=gL; gd[1:]+=gL
    coeff=A(stage['monitor_coeff']); strength=float(stage['monitor_strength'])
    gX+=(gr*rho*strength)[:,None]*coeff[None,:]
    return gX,gd[1:-1],gu[1:-1]


def _periodic_centers(faces,period):
    f=A(faces); return 0.5*(f[:-1]+f[1:])


def recovered_slopes(donor,X,tau,period):
    d=A(donor); X=A(X); n=len(X); c=_periodic_centers(d,period)
    den=np.empty(n); g=np.empty_like(X)
    for i in range(n):
        im=(i-1)%n; ip=(i+1)%n
        cm=c[im]-(period if im>i else 0.0)
        cp=c[ip]+(period if ip<i else 0.0)
        den[i]=cp-cm
        g[i]=(X[ip]-X[im])/den[i]
    M=np.eye(n)*(1.0+2.0*tau)
    for i in range(n): M[i,(i-1)%n]-=tau; M[i,(i+1)%n]-=tau
    m=np.linalg.solve(M,g)
    return m,dict(centers=c,den=den,M=M)


def _cell_at(faces,x):
    j=int(np.searchsorted(faces,x,side='right')-1)
    return max(0,min(j,len(faces)-2))


def transfer(donor,target,X,tau,period):
    """Conservative overlap of a globally recovered piecewise-linear donor field."""
    d=A(donor); t=A(target); X=A(X); L=np.diff(t); m,saux=recovered_slopes(d,X,float(tau),period)
    H=np.zeros((len(t)-1,X.shape[1])); seg=[]; i=j=0; eps=2e-15; c=saux['centers']
    while i<len(d)-1 and j<len(t)-1:
        lo=max(d[i],t[j]); hi=min(d[i+1],t[j+1])
        if hi>lo+eps:
            ell=hi-lo
            H[j]+=X[i]*ell+0.5*m[i]*((hi-c[i])**2-(lo-c[i])**2)
            seg.append((j,i,lo,hi))
        if d[i+1] < t[j+1]-eps: i+=1
        elif t[j+1] < d[i+1]-eps: j+=1
        else: i+=1; j+=1
    H/=L[:,None]
    return H,dict(segments=seg,slopes=m,slope_aux=saux)


def transfer_reverse_reconstructed(donor,target,X,H,aux,gH,tau,period):
    """Reverse reconstructed transfer on its fixed overlap topology."""
    d=A(donor); t=A(target); X=A(X); H=A(H); gH=A(gH); L=np.diff(t)
    m=aux['slopes']; c=aux['slope_aux']['centers']; den=aux['slope_aux']['den']; M=aux['slope_aux']['M']
    gX=np.zeros_like(X); gm=np.zeros_like(m); gc=np.zeros_like(c); gd=np.zeros_like(d); gt=np.zeros_like(t)
    # Interior integrals: values, recovered slopes, and center dependence.
    for q,i,lo,hi in aux['segments']:
        fac=gH[q]/L[q]; ell=hi-lo
        gX[i]+=fac*ell
        gm[i]+=fac*(0.5*((hi-c[i])**2-(lo-c[i])**2))
        gc[i]+=-ell*float(fac@m[i])
    # Moving target boundaries differentiate an integral average by the local trace.
    for q in range(len(t)-1):
        il=_cell_at(d,t[q]); ir=_cell_at(d,t[q+1])
        pl=X[il]+m[il]*(t[q]-c[il]); pr=X[ir]+m[ir]*(t[q+1]-c[ir])
        gt[q]+=float(gH[q]@(H[q]-pl))/L[q]
        gt[q+1]+=float(gH[q]@(pr-H[q]))/L[q]
    # A moving donor face changes which one-sided reconstruction contributes.
    for j in range(1,len(d)-1):
        q=_cell_at(t,d[j]); left=X[j-1]+m[j-1]*(d[j]-c[j-1]); right=X[j]+m[j]*(d[j]-c[j])
        gd[j]+=float(gH[q]@(left-right))/L[q]
    # Slopes are the solution of one global cyclic recovery system.
    gg=np.linalg.solve(M.T,gm)
    for i in range(len(X)):
        im=(i-1)%len(X); ip=(i+1)%len(X)
        gX[ip]+=gg[i]/den[i]; gX[im]-=gg[i]/den[i]
        diff=X[ip]-X[im]
        gden=-float(gg[i]@diff)/(den[i]*den[i])
        gc[ip]+=gden; gc[im]-=gden
    # Cell centers depend on both donor faces.
    gd[:-1]+=0.5*gc; gd[1:]+=0.5*gc
    return gX,gd[1:-1],gt[1:-1]

def solve_scalar_y(H,alpha,beta,q,y0=None):
    y=H.copy() if y0 is None else y0.copy()
    for _ in range(30):
        f=alpha*np.log(y/H)+beta*(y-H)+q
        h=alpha/y+beta
        s=f/h
        fac=1.0
        bad=s>0
        if np.any(bad): fac=min(fac,0.90*float(np.min(y[bad]/s[bad])))
        y-=fac*s
        if np.max(np.abs(fac*s))<3e-14: break
    return y


def solve_projection(stage,H,B,b):
    alpha=A(stage['alpha']); beta=A(stage['beta']); L=B[:,0]; n=len(L)
    Y=np.empty_like(H); Lam=np.empty((4,3)); Dall=np.empty_like(H)
    for c in range(4):
        lam=np.zeros(3); y=H[:,c].copy(); old=1e300
        for _ in range(35):
            q=(B@lam)/L
            y=solve_scalar_y(H[:,c],alpha[:,c],beta[:,c],q,y)
            r=B.T@y-b[c]
            rn=np.linalg.norm(r,np.inf)
            if rn<3e-12: break
            h=alpha[:,c]/y+beta[:,c]; D=L*h
            M=B.T@((1.0/D)[:,None]*B)
            dl=np.linalg.solve(M,r)
            # Small multiplier line search; y is resolved at each trial.
            fac=1.0; accepted=False
            for _ls in range(12):
                lt=lam+fac*dl; qt=(B@lt)/L
                yt=solve_scalar_y(H[:,c],alpha[:,c],beta[:,c],qt,y)
                rt=B.T@yt-b[c]
                if np.linalg.norm(rt,np.inf) < rn:
                    lam=lt; y=yt; accepted=True; break
                fac*=0.5
            if not accepted: lam+=dl
            old=rn
        else: raise RuntimeError('reduced projection solve did not converge')
        Y[:,c]=y; Lam[c]=lam; Dall[:,c]=L*(alpha[:,c]/y+beta[:,c])
    return Y,Lam,Dall




def _constraint_rows(B):
    """12 moment equations as an n x 4 x 12 sparse-in-component tensor."""
    n=len(B); E=np.zeros((n,4,12),dtype=B.dtype)
    for c in range(4): E[:,c,3*c:3*c+3]=B
    return E


def edge_info(stage,H,B):
    L=B[:,0]; nxt=np.roll(L,-1)
    harmonic=2*L*nxt/(L+nxt)
    sens=A(stage['edge_sensitivity']); strength=A(stage['edge_strength'])
    factor=1+sens*H[:,0]*np.roll(H[:,1],-1)
    return strength*harmonic*factor,A(stage['edge_metric']),A(stage['edge_target'])


def edge_force(stage,H,Y,B):
    w,R,target=edge_info(stage,H,B)
    e=np.roll(Y-H,-1,axis=0)-(Y-H)-target
    v=w[:,None]*np.einsum('tcd,td->tc',R,e)
    return np.roll(v,1,axis=0)-v


def curvature_info(stage,H,B):
    L=B[:,0]; Lu=np.roll(L,1); Lv=np.roll(L,-1)
    span=(Lu+2.0*L+Lv)/4.0
    sens=A(stage['curvature_sensitivity']); strength=A(stage['curvature_strength'])
    factor=1.0+sens*np.roll(H[:,2],1)*np.roll(H[:,3],-1)
    w=strength*span*factor
    return (w,A(stage['curvature_metric']),A(stage['curvature_target']),
            A(stage['curvature_nonlinearity']))


def curvature_force(stage,H,Y,B):
    w,R,target,gamma=curvature_info(stage,H,B)
    d=Y-H
    r=np.roll(d,1,axis=0)-2.0*d+np.roll(d,-1,axis=0)-target
    z=np.einsum('tcd,td->tc',R,r)
    q=np.einsum('tc,tc->t',r,z)
    a=w[:,None]*(1.0+gamma*q)[:,None]*z
    return np.roll(a,-1,axis=0)-2.0*a+np.roll(a,1,axis=0)


def curvature_hessian(stage,H,Y,B):
    n=len(H); D=np.zeros((4*n,4*n))
    w,R,target,gamma=curvature_info(stage,H,B)
    d=Y-H
    r=np.roll(d,1,axis=0)-2.0*d+np.roll(d,-1,axis=0)-target
    for t in range(n):
        u=(t-1)%n; v=(t+1)%n
        z=R[t]@r[t]; q=float(r[t]@z)
        J=w[t]*((1.0+gamma[t]*q)*R[t]+2.0*gamma[t]*np.outer(z,z))
        ids=[u,t,v]; coeff=[1.0,-2.0,1.0]
        for ia,a in zip(ids,coeff):
            I=slice(4*ia,4*ia+4)
            for ib,b in zip(ids,coeff):
                K=slice(4*ib,4*ib+4)
                D[I,K]+=a*b*J
    return D


def primal_hessian(stage,H,Y,B):
    n=len(H); L=B[:,0]; G=A(stage['component_coupling']);
    alpha=A(stage['alpha']); beta=A(stage['beta']);w,R,_=edge_info(stage,H,B)
    D=np.zeros((4*n,4*n))
    for t in range(n):
        v=(t+1)%n; i=slice(4*t,4*t+4); j=slice(4*v,4*v+4)
        D[i,i]+=L[t]*(G[t]+np.diag(alpha[t]/Y[t]+beta[t]))
        a=w[t]*R[t]
        D[i,i]+=a;D[j,j]+=a;D[i,j]-=a;D[j,i]-=a
    D+=curvature_hessian(stage,H,Y,B)
    return D


def _stage2_bounds(stage,H):
    """State-relative box bounds. Ratios are immutable input data; H carries
    the cross-stage dependence. The active set is guaranteed strict in valid
    cases, so derivatives use the locally constant active-set branch."""
    if 'bound_lower_ratio' not in stage:
        return np.full_like(H,-np.inf),np.full_like(H,np.inf)
    lo=A(stage['bound_lower_ratio'])*H
    hi=A(stage['bound_upper_ratio'])*H
    return lo,hi


def _solve_fixed_active(stage,H,B,b,active_lo,active_hi,Y0=None,lam0=None):
    alpha=A(stage['alpha']);beta=A(stage['beta']);G=A(stage['component_coupling'])
    L=B[:,0];n=len(L);E=_constraint_rows(B).reshape(4*n,12)
    lo,hi=_stage2_bounds(stage,H)
    active=active_lo|active_hi
    free=~active.ravel()
    Y=H.copy() if Y0 is None else Y0.copy()
    Y[active_lo]=lo[active_lo];Y[active_hi]=hi[active_hi]
    lam=np.zeros(12) if lam0 is None else np.asarray(lam0,float).reshape(-1).copy()
    # Keep free variables strictly positive and inside the open box.
    Y=np.maximum(Y,1e-12)
    Y[~active]=np.minimum(np.maximum(Y[~active],lo[~active]+1e-11),hi[~active]-1e-11)
    for _ in range(60):
        delta=Y-H
        phi=alpha*np.log(Y/H)+beta*delta+np.einsum('tcd,td->tc',G,delta)
        fs=L[:,None]*phi+(E@lam).reshape(Y.shape)+edge_force(stage,H,Y,B)+curvature_force(stage,H,Y,B)
        fc=E.T@Y.ravel()-b.reshape(-1)
        rf=fs.ravel()[free]
        F=np.r_[rf,fc]
        rn=np.linalg.norm(F,np.inf)
        if rn<8e-13: break
        D=primal_hessian(stage,H,Y,B)
        Dff=D[np.ix_(free,free)]
        Ef=E[free]
        K=np.block([[Dff,Ef],[Ef.T,np.zeros((12,12))]])
        z=np.linalg.solve(K,-F)
        dy=np.zeros(4*n);dy[free]=z[:free.sum()]
        dl=z[free.sum():]
        dy=dy.reshape(Y.shape)
        fac=1.0
        neg=(dy<0)&(~active_lo)&(~active_hi)
        if np.any(neg): fac=min(fac,0.90*float(np.min(-Y[neg]/dy[neg])))
        # Free variables must remain strictly within inactive bounds.
        up=(dy>0)&(~active)
        if np.any(up): fac=min(fac,0.90*float(np.min((hi[up]-Y[up])/dy[up])))
        dn=(dy<0)&(~active)
        if np.any(dn): fac=min(fac,0.90*float(np.min((lo[dn]-Y[dn])/dy[dn])))
        accepted=False
        for _ls in range(28):
            yy=Y+fac*dy;ll=lam+fac*dl
            yy[active_lo]=lo[active_lo];yy[active_hi]=hi[active_hi]
            if yy.min()>0 and np.all(yy[~active]>lo[~active]) and np.all(yy[~active]<hi[~active]):
                dd=yy-H
                ph=alpha*np.log(yy/H)+beta*dd+np.einsum('tcd,td->tc',G,dd)
                rt=L[:,None]*ph+(E@ll).reshape(Y.shape)+edge_force(stage,H,yy,B)+curvature_force(stage,H,yy,B)
                rc=E.T@yy.ravel()-b.reshape(-1)
                Ft=np.r_[rt.ravel()[free],rc]
                if np.linalg.norm(Ft,np.inf) < rn*(1-1e-6*fac):
                    accepted=True;break
            fac*=0.5
        if not accepted: raise RuntimeError('bound-active Newton line search failed')
        Y=yy;lam=ll
    else: raise RuntimeError('bound-active Newton did not converge')
    D=primal_hessian(stage,H,Y,B)
    delta=Y-H
    phi=alpha*np.log(Y/H)+beta*delta+np.einsum('tcd,td->tc',G,delta)
    stat=L[:,None]*phi+(E@lam).reshape(Y.shape)+edge_force(stage,H,Y,B)+curvature_force(stage,H,Y,B)
    return Y,lam,D,stat


_ACTIVE_HINT={}

def solve_projection_coupled(stage,H,B,b):
    """Strict active-set box-constrained stage-2 KKT solve.

    The moment constraints remain equalities. State-relative bounds introduce a
    nontrivial active-set branch; valid cases guarantee strict complementarity
    and branch stability over every requested derivative perturbation.
    """
    if 'bound_lower_ratio' not in stage:
        # Legacy unconstrained branch retained for generation/bootstrap.
        alpha=A(stage['alpha']);beta=A(stage['beta']);G=A(stage['component_coupling'])
        L=B[:,0];E=_constraint_rows(B).reshape(4*len(L),12);Y=H.copy();lam=np.zeros(12)
        for _ in range(45):
            delta=Y-H
            phi=alpha*np.log(Y/H)+beta*delta+np.einsum('tcd,td->tc',G,delta)
            fs=L[:,None]*phi+(E@lam).reshape(Y.shape)+edge_force(stage,H,Y,B)+curvature_force(stage,H,Y,B)
            fc=E.T@Y.ravel()-b.reshape(-1)
            rn=max(np.linalg.norm(fs,np.inf),np.linalg.norm(fc,np.inf))
            if rn<7e-13: break
            D=primal_hessian(stage,H,Y,B)
            De=np.linalg.solve(D,np.column_stack((E,fs.ravel())))
            U=De[:,:12];uf=De[:,12]
            M=E.T@U
            dl=np.linalg.solve(M,fc-E.T@uf)
            dy=(-uf-U@dl).reshape(Y.shape)
            fac=1.0;neg=dy<0
            if np.any(neg):fac=min(fac,0.9*float(np.min(-Y[neg]/dy[neg])))
            accepted=False
            for _ls in range(24):
                yy=Y+fac*dy;ll=lam+fac*dl
                if yy.min()>0:
                    dd=yy-H
                    ph=alpha*np.log(yy/H)+beta*dd+np.einsum('tcd,td->tc',G,dd)
                    rt=L[:,None]*ph+(E@ll).reshape(Y.shape)+edge_force(stage,H,yy,B)+curvature_force(stage,H,yy,B)
                    rc=E.T@yy.ravel()-b.reshape(-1)
                    if max(np.linalg.norm(rt,np.inf),np.linalg.norm(rc,np.inf)) < rn*(1-1e-5*fac):
                        accepted=True;break
                fac*=0.5
            if not accepted: raise RuntimeError('nonlocal Newton line search failed')
            Y=yy;lam=ll
        else:raise RuntimeError('nonlocal Newton did not converge')
        return Y,lam.reshape(4,3),primal_hessian(stage,H,Y,B),np.zeros_like(Y,dtype=np.int8)

    lo,hi=_stage2_bounds(stage,H)
    key=(H.shape,A(stage['bound_lower_ratio']).tobytes(),A(stage['bound_upper_ratio']).tobytes())
    hint=_ACTIVE_HINT.get(key)
    if hint is not None:
        # Warm start from the last converged branch (derivative perturbations
        # stay on one strict branch).  Every exit below re-verifies the full
        # KKT conditions; a hint that does not even admit a fixed-branch solve
        # is discarded in favour of the cold start.
        active_lo=hint[0].copy();active_hi=hint[1].copy()
        Y=np.clip(H,lo*(1+1e-9),hi*(1-1e-9));lam=np.zeros(12)
        try:
            Y,lam,_,_=_solve_fixed_active(stage,H,B,b,active_lo,active_hi,Y,lam)
        except RuntimeError:
            hint=None
    if hint is None:
        st=dict(stage);st.pop('bound_lower_ratio');st.pop('bound_upper_ratio')
        Yu,Lu,_,_=solve_projection_coupled(st,H,B,b)
        active_lo=Yu < lo
        active_hi=Yu > hi
        Y=Yu;lam=Lu.reshape(-1)
    seen=set();batch_ok=True;prev=None
    for _outer in range(600):
        try:
            Y,lam,D,stat=_solve_fixed_active(stage,H,B,b,active_lo,active_hi,Y,lam)
        except RuntimeError:
            # A batch update can produce a transiently infeasible branch; undo
            # it and continue with single changes from the last good branch.
            if prev is None: raise
            active_lo,active_hi,Y,lam=prev;batch_ok=False
            Y,lam,D,stat=_solve_fixed_active(stage,H,B,b,active_lo,active_hi,Y,lam)
        prev=(active_lo.copy(),active_hi.copy(),Y.copy(),lam.copy())
        active=active_lo|active_hi
        free=~active
        vlo=np.where(free,(lo-Y)/np.maximum(1.0,np.abs(lo)),-np.inf)
        vhi=np.where(free,(Y-hi)/np.maximum(1.0,np.abs(hi)),-np.inf)
        badlo=np.where(active_lo,-stat,-np.inf) # lower requires stat >= 0
        badhi=np.where(active_hi, stat,-np.inf) # upper requires stat <= 0
        viol=max(float(np.max(vlo)),float(np.max(vhi)))>2e-11
        wrong=max(float(np.max(badlo)),float(np.max(badhi)))>2e-10
        if not viol and not wrong:
            code=active_lo.astype(np.int8)-active_hi.astype(np.int8)
            _ACTIVE_HINT[key]=(active_lo.copy(),active_hi.copy())
            return Y,lam.reshape(4,3),D,code
        sig=(active_lo.tobytes(),active_hi.tobytes())
        batch=batch_ok and sig not in seen and _outer<60
        seen.add(sig)
        if batch:
            # Primal-dual style batch update: add every violated free bound and
            # release every wrong-sign active bound at once.
            active_lo=(active_lo&~(badlo>2e-10))|(vlo>2e-11)
            active_hi=(active_hi&~(badhi>2e-10))|(vhi>2e-11)
            continue
        # Cycling guard: fall back to one change at a time.
        if viol:
            if float(np.max(vlo))>=float(np.max(vhi)):
                idx=np.unravel_index(int(np.argmax(vlo)),Y.shape);active_lo[idx]=True
            else:
                idx=np.unravel_index(int(np.argmax(vhi)),Y.shape);active_hi[idx]=True
        else:
            if float(np.max(badlo))>=float(np.max(badhi)):
                idx=np.unravel_index(int(np.argmax(badlo)),Y.shape);active_lo[idx]=False
            else:
                idx=np.unravel_index(int(np.argmax(badhi)),Y.shape);active_hi[idx]=False
    raise RuntimeError('active-set iteration did not converge')

def projection_reverse_coupled(stage,H,Y,B,Lam,Dinfo,gy):
    """Adjoint on the locally constant strict active-set branch."""
    if isinstance(Dinfo,tuple): D,active_code=Dinfo
    else: D,active_code=Dinfo,np.zeros_like(Y,dtype=np.int8)
    alpha=A(stage['alpha']);beta=A(stage['beta']);G=A(stage['component_coupling']);L=B[:,0]
    n=len(L);E=_constraint_rows(B).reshape(4*n,12)
    active2=(active_code!=0);active=active2.ravel();free=~active
    Dff=D[np.ix_(free,free)];Ef=E[free]
    K=np.block([[Dff,Ef],[Ef.T,np.zeros((12,12))]])
    rhs=np.r_[gy.ravel()[free],np.zeros(12)]
    sol=np.linalg.solve(K,rhs)
    pflat=np.zeros(4*n);pflat[free]=sol[:free.sum()]
    p=pflat.reshape(n,4);q=sol[free.sum():]
    delta=Y-H
    phi=alpha*np.log(Y/H)+beta*delta+np.einsum('tcd,td->tc',G,delta)
    gH=L[:,None]*((alpha/H+beta)*p+np.einsum('tcd,tc->td',G,p))
    qq=q.reshape(4,3)
    gB=np.zeros_like(B)
    gB[:,0]=-(p*(phi+Lam[:,0][None,:])+Y*qq[:,0][None,:]).sum(axis=1)
    for k in (1,2):
        gB[:,k]=-(p*Lam[:,k][None,:]+Y*qq[:,k][None,:]).sum(axis=1)

    w,R,target=edge_info(stage,H,B)
    sens=A(stage['edge_sensitivity']);strength=A(stage['edge_strength'])
    for t in range(n):
        v=(t+1)%n
        edge=delta[v]-delta[t]-target[t]
        adj=p[v]-p[t]
        Ra=R[t]@adj
        re=R[t]@edge
        coefficient=float(adj@re)
        # e = (Y_v-H_v)-(Y_t-H_t)-target; here Y is fixed.
        gH[t]-=w[t]*Ra
        gH[v]+=w[t]*Ra
        l=L[t];lv=L[v];sm=l+lv
        harmonic=2*l*lv/sm
        factor=1+sens[t]*H[t,0]*H[v,1]
        gH[t,0]-=coefficient*strength[t]*harmonic*sens[t]*H[v,1]
        gH[v,1]-=coefficient*strength[t]*harmonic*sens[t]*H[t,0]
        # B[t,0] is cell length, and both incident lengths move.
        gB[t,0]-=coefficient*strength[t]*factor*(2*lv*lv/(sm*sm))
        gB[v,0]-=coefficient*strength[t]*factor*(2*l*l/(sm*sm))

    # Periodic three-cell curvature penalty.  The KKT adjoint contracts the
    # solution-dependent block-pentadiagonal force; the explicit H/B terms
    # below account for the residual itself and the transported-state/geometry
    # dependence of its weight.
    cw,CR,ctarget,cgamma=curvature_info(stage,H,B)
    cstrength=A(stage['curvature_strength']); csens=A(stage['curvature_sensitivity'])
    corr=Y-H
    cres=np.roll(corr,1,axis=0)-2.0*corr+np.roll(corr,-1,axis=0)-ctarget
    for t in range(n):
        u=(t-1)%n; v=(t+1)%n
        z=CR[t]@cres[t]; qv=float(cres[t]@z)
        base=(1.0+cgamma[t]*qv)*z
        a=cw[t]*base
        ps=p[u]-2.0*p[t]+p[v]
        J=cw[t]*((1.0+cgamma[t]*qv)*CR[t]+2.0*cgamma[t]*np.outer(z,z))
        jr=J@ps
        gH[u]+=jr; gH[t]-=2.0*jr; gH[v]+=jr
        coefficient=float(ps@base)
        Lu=L[u]; Lt=L[t]; Lv=L[v]
        span=(Lu+2.0*Lt+Lv)/4.0
        factor=1.0+csens[t]*H[u,2]*H[v,3]
        gH[u,2]-=coefficient*cstrength[t]*span*csens[t]*H[v,3]
        gH[v,3]-=coefficient*cstrength[t]*span*csens[t]*H[u,2]
        common=coefficient*cstrength[t]*factor
        gB[u,0]-=0.25*common
        gB[t,0]-=0.50*common
        gB[v,0]-=0.25*common
    # Active state-relative bounds are equality branches Y = ratio * H.  The
    # direct probe sensitivity and the implicit free-system coupling both feed
    # back through that branch.
    if np.any(active2):
        rlo=A(stage['bound_lower_ratio']);rhi=A(stage['bound_upper_ratio'])
        ratio=np.where(active_code>0,rlo,np.where(active_code<0,rhi,0.0))
        eq=(E@q).reshape(n,4)
        dp=(D@pflat).reshape(n,4)
        gH[active2]+=ratio[active2]*(gy[active2]-dp[active2]-eq[active2])
    return gH,gB,qq


def rhs(X,B): return X.T@B


def x0(data):
    S=A(data['source']['state'])
    return np.r_[S.ravel(),A(data['stage1']['eta']),A(data['stage2']['eta'])]


def unpack(data,x=None):
    S0=A(data['source']['state']); n=len(S0); n1=len(data['stage1']['eta'])
    if x is None: return S0.copy(),A(data['stage1']['eta']),A(data['stage2']['eta'])
    x=A(x); return x[:4*n].reshape(n,4),x[4*n:4*n+n1],x[4*n+n1:]


def forward(data,x=None):
    period=float(data['period']); S,e1,e2=unpack(data,x)
    f0=A(data['source']['faces']); B0=fixed_basis(f0,period)
    f1,B1,M1=adaptive_mesh(data['stage1'],e1,period,f0,S)
    H1,T1=transfer(f0,f1,S,float(data['stage1']['reconstruction_tau']),period)
    Y1,L1,D1=solve_projection(data['stage1'],H1,B1,rhs(S,B0))
    f2,B2,M2=adaptive_mesh(data['stage2'],e2,period,f1,Y1)
    H2,T2=transfer(f1,f2,Y1,float(data['stage2']['reconstruction_tau']),period)
    Y2,L2,D2,AC2=solve_projection_coupled(data['stage2'],H2,B2,rhs(Y1,B1)); D2=(D2,AC2)
    return dict(S=S,e1=e1,e2=e2,f0=f0,B0=B0,f1=f1,B1=B1,M1=M1,H1=H1,T1=T1,Y1=Y1,L1=L1,D1=D1,
                f2=f2,B2=B2,M2=M2,H2=H2,T2=T2,Y2=Y2,L2=L2,D2=D2)


def probe_direct(pr,F):
    d2=F['Y2']-A(pr['final_reference']); d1=F['Y1']-A(pr['stage1_reference'])
    fw=A(pr['final_weight']); sw=A(pr['stage1_weight'])
    sf=float(pr['final_scale']); s1=float(pr['stage1_scale'])
    val=0.5*sf*np.sum(F['B2'][:,0,None]*fw*d2*d2)
    val+=0.5*s1*np.sum(F['B1'][:,0,None]*sw*d1*d1)
    val+=0.5*float(pr['mesh1_scale'])*np.sum(A(pr['mesh1_weight'])*F['e1']**2)
    val+=0.5*float(pr['mesh2_scale'])*np.sum(A(pr['mesh2_weight'])*F['e2']**2)
    gy2=sf*F['B2'][:,0,None]*fw*d2
    gy1=s1*F['B1'][:,0,None]*sw*d1
    gB2=np.zeros_like(F['B2']); gB2[:,0]=0.5*sf*np.sum(fw*d2*d2,axis=1)
    gB1=np.zeros_like(F['B1']); gB1[:,0]=0.5*s1*np.sum(sw*d1*d1,axis=1)
    ge1=float(pr['mesh1_scale'])*A(pr['mesh1_weight'])*F['e1']
    ge2=float(pr['mesh2_scale'])*A(pr['mesh2_weight'])*F['e2']
    return float(val),gy1,gy2,gB1,gB2,ge1,ge2


def projection_reverse(stage,H,Y,B,Lam,D,gy):
    alpha=A(stage['alpha']); beta=A(stage['beta']); L=B[:,0]
    p=np.empty_like(Y); pl=np.empty((4,3)); gH=np.zeros_like(H); gB=np.zeros_like(B)
    phi=alpha*np.log(Y/H)+beta*(Y-H)
    for c in range(4):
        dinv=1.0/D[:,c]
        M=B.T@(dinv[:,None]*B)
        plc=np.linalg.solve(M,B.T@(dinv*gy[:,c]))
        pc=dinv*(gy[:,c]-B@plc)
        p[:,c]=pc; pl[c]=plc
        gH[:,c]=pc*L*(alpha[:,c]/H[:,c]+beta[:,c])
    for t in range(len(L)):
        for c in range(4):
            gB[t,0]-=p[t,c]*(phi[t,c]+Lam[c,0])+pl[c,0]*Y[t,c]
            gB[t,1]-=p[t,c]*Lam[c,1]+pl[c,1]*Y[t,c]
            gB[t,2]-=p[t,c]*Lam[c,2]+pl[c,2]*Y[t,c]
    return gH,gB,pl


def basis_reverse(faces,gB,period):
    f=A(faces); k=2*math.pi/period; gf=np.zeros(len(f))
    for t in range(len(f)-1):
        l=f[t]; r=f[t+1]; g0,gc,gs=gB[t]
        gf[t]   += -g0-gc*math.cos(k*l)-gs*math.sin(k*l)
        gf[t+1] +=  g0+gc*math.cos(k*r)+gs*math.sin(k*r)
    return gf[1:-1]


def cell_at(faces,x):
    j=int(np.searchsorted(faces,x,side='right')-1)
    return max(0,min(j,len(faces)-2))


def transfer_reverse(donor,target,X,H,W,gH):
    d=A(donor); t=A(target); L=np.diff(t)
    gX=W.T@(gH/L[:,None])
    gd=np.zeros(len(d)); gt=np.zeros(len(t))
    for q in range(len(t)-1):
        il=cell_at(d,t[q]); ir=cell_at(d,t[q+1])
        gt[q]+=float(gH[q]@((H[q]-X[il])/L[q]))
        gt[q+1]+=float(gH[q]@((X[ir]-H[q])/L[q]))
    for j in range(1,len(d)-1):
        q=cell_at(t,d[j])
        gd[j]+=float(gH[q]@((X[j-1]-X[j])/L[q]))
    return gX,gd[1:-1],gt[1:-1]


def gradient(data,pr,F):
    period=float(data['period'])
    val,gy1d,gy2,gB1d,gB2d,ge1,ge2=probe_direct(pr,F)
    gH2,gB2p,gb2=projection_reverse_coupled(data['stage2'],F['H2'],F['Y2'],F['B2'],F['L2'],F['D2'],gy2)
    gY1t,gf1_from_t2,gf2_from_t2=transfer_reverse_reconstructed(F['f1'],F['f2'],F['Y1'],F['H2'],F['T2'],gH2,
                                                    float(data['stage2']['reconstruction_tau']),period)
    gY1b=F['B1']@gb2.T
    gB1b=F['Y1']@gb2
    gf2_from_B=basis_reverse(F['f2'],gB2d+gB2p,period)
    gf2_total=gf2_from_t2+gf2_from_B
    gY1m,gf1_from_m2,geta2=adaptive_mesh_reverse(data['stage2'],F['e2'],period,F['f1'],F['Y1'],F['M2'],gf2_total)
    gout2=ge2+geta2

    gy1=gy1d+gY1t+gY1b+gY1m
    gH1,gB1p,gb1=projection_reverse(data['stage1'],F['H1'],F['Y1'],F['B1'],F['L1'],F['D1'],gy1)
    gSt,_gf0_from_t1,gf1_from_t1=transfer_reverse_reconstructed(F['f0'],F['f1'],F['S'],F['H1'],F['T1'],gH1,
                                                   float(data['stage1']['reconstruction_tau']),period)
    gSb=F['B0']@gb1.T
    gf1_from_B=basis_reverse(F['f1'],gB1d+gB1b+gB1p,period)
    gf1_total=gf1_from_t2+gf1_from_m2+gf1_from_t1+gf1_from_B
    gSm,_gf0_from_m1,geta1=adaptive_mesh_reverse(data['stage1'],F['e1'],period,F['f0'],F['S'],F['M1'],gf1_total)
    gout1=ge1+geta1
    gS=gSt+gSb+gSm
    return val,np.r_[gS.ravel(),gout1,gout2]

def direction(data,spec):
    n=len(data['source']['state']); n1=len(data['stage1']['eta']); n2=len(data['stage2']['eta'])
    d=np.zeros(4*n+n1+n2)
    for i,c,v in spec.get('source',[]): d[4*int(i)+int(c)]=float(v)
    for i,v in spec.get('stage1_shape',[]): d[4*n+int(i)]=float(v)
    for i,v in spec.get('stage2_shape',[]): d[4*n+n1+int(i)]=float(v)
    return d


def pack(data,g,prefix):
    n=len(data['source']['state']); n1=len(data['stage1']['eta'])
    gs=g[:4*n].reshape(n,4); g1=g[4*n:4*n+n1]; g2=g[4*n+n1:]
    return {
        'source_'+prefix:[{'id':data['source']['ids'][i],prefix+'_state':[float(z) for z in gs[i]]} for i in range(n)],
        'stage1_shape_'+prefix:[{'id':data['stage1']['shape_ids'][i],prefix+'_shape':float(g1[i])} for i in range(n1)],
        'stage2_shape_'+prefix:[{'id':data['stage2']['shape_ids'][i],prefix+'_shape':float(g2[i])} for i in range(len(g2))],
    }


def solve(data):
    x=x0(data); F=forward(data,x); probes=data['probes']
    base=[]
    for pr in probes: base.append(gradient(data,pr,F))
    dirs=[direction(data,d) for d in data['directions']]; Dn=len(dirs); hv=[[None]*Dn for _ in probes]
    # Each HVP is a directional derivative of the exact analytic gradient. A
    # single-step central difference carries an O(h^2) truncation error that is
    # too coarse here, so take two steps and Richardson-extrapolate (the O(h^2)
    # term cancels, leaving an essentially exact product).
    step0=float(data.get('hvp_step',3e-5))
    for j,d in enumerate(dirs):
        mx=max(1.0,float(np.max(np.abs(d)))); h1=step0/mx; h2=0.5*step0/mx
        Fp1=forward(data,x+h1*d); Fm1=forward(data,x-h1*d)
        Fp2=forward(data,x+h2*d); Fm2=forward(data,x-h2*d)
        for p,pr in enumerate(probes):
            _,gp1=gradient(data,pr,Fp1); _,gm1=gradient(data,pr,Fm1)
            _,gp2=gradient(data,pr,Fp2); _,gm2=gradient(data,pr,Fm2)
            cd1=(gp1-gm1)/(2*h1); cd2=(gp2-gm2)/(2*h2)
            hv[p][j]=(4*cd2-cd1)/3.0
    out={'format_version':12,'stage1':{'state':F['Y1'].tolist(),'dual':F['L1'].tolist()},
         'stage2':{'state':F['Y2'].tolist(),'dual':F['L2'].tolist()},'probes':[]}
    for p,pr in enumerate(probes):
        val,g=base[p]; row={'id':pr['id'],'value':float(val)}; row.update(pack(data,g,'vjp'))
        batch=[]
        for j,h in enumerate(hv[p]):
            rr={'id':data['directions'][j]['id']}; rr.update(pack(data,h,'hvp')); batch.append(rr)
        row['hvp_batch']=batch
        M=np.empty((Dn,Dn))
        for i in range(Dn):
            for j in range(Dn): M[i,j]=0.5*(dirs[i]@hv[p][j]+dirs[j]@hv[p][i])
        row['curvature_matrix']=M.tolist(); ew,ev=np.linalg.eigh(M); v=ev[:,0]
        for z in v:
            if abs(z)>1e-12:
                if z<0: v=-v
                break
        row['min_curvature']={'eigenvalue':float(ew[0]),'eigenvector':[float(z) for z in v]}
        out['probes'].append(row)
    return out


def main():
    if len(sys.argv)!=3: raise SystemExit('usage: solver INPUT_JSON OUTPUT_JSON')
    data=json.load(open(sys.argv[1])); out=solve(data)
    Path(sys.argv[2]).write_text(json.dumps(out,separators=(',',':'))+'\n')

if __name__=='__main__': main()
