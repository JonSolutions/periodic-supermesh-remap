import math
import numpy as np


def A(x): return np.asarray(x,dtype=np.float64)


def unpack(case,vec=None):
    S=A(case['source']['state']); n=S.shape[0]; m1=len(case['stage1']['eta'])
    if vec is None:
        return S.copy(),A(case['stage1']['eta']),A(case['stage2']['eta'])
    v=A(vec)
    return v[:4*n].reshape(n,4),v[4*n:4*n+m1],v[4*n+m1:]


def base_vector(case):
    S,e1,e2=unpack(case); return np.r_[S.ravel(),e1,e2]


def direction(case,spec):
    n=len(case['source']['state']); n1=len(case['stage1']['eta']); n2=len(case['stage2']['eta'])
    d=np.zeros(4*n+n1+n2)
    for i,c,v in spec.get('source',[]): d[4*int(i)+int(c)]=float(v)
    for i,v in spec.get('stage1_shape',[]): d[4*n+int(i)]=float(v)
    for i,v in spec.get('stage2_shape',[]): d[4*n+n1+int(i)]=float(v)
    return d


def basis_rows(faces,period):
    f=A(faces); k=2*math.pi/period
    l=f[:-1]; r=f[1:]
    return np.column_stack((r-l,(np.sin(k*r)-np.sin(k*l))/k,(np.cos(k*l)-np.cos(k*r))/k))


def adaptive_faces(stage,eta,period,donor_faces,donor_state):
    d=A(donor_faces); X=A(donor_state); u=A(stage['faces0']).copy(); u[1:-1]+=A(eta); u[0]=0.0;u[-1]=period
    rho=np.exp(float(stage['monitor_strength'])*(X@A(stage['monitor_coeff'])))
    q=rho*np.diff(d); cum=np.r_[0.0,np.cumsum(q)]; Q=float(cum[-1])
    out=np.empty_like(u);out[0]=0.0;out[-1]=period
    for j in range(1,len(u)-1):
        y=(u[j]/period)*Q; i=int(np.searchsorted(cum,y,side='right')-1);i=max(0,min(i,len(rho)-1))
        out[j]=d[i]+(y-cum[i])/rho[i]
    if np.min(np.diff(out))<=0:raise ValueError('non-ordered adaptive mesh')
    return out


def _slopes(faces,X,tau,period):
    d=A(faces);X=A(X);n=len(X);c=0.5*(d[:-1]+d[1:]);g=np.empty_like(X)
    for i in range(n):
        im=(i-1)%n;ip=(i+1)%n
        cm=c[im]-(period if im>i else 0.0);cp=c[ip]+(period if ip<i else 0.0)
        g[i]=(X[ip]-X[im])/(cp-cm)
    K=np.eye(n)*(1+2*tau)
    for i in range(n):K[i,(i-1)%n]-=tau;K[i,(i+1)%n]-=tau
    return np.linalg.solve(K,g),c


def map_state(donor_faces,target_faces,X,tau,period):
    d=A(donor_faces);t=A(target_faces);X=A(X);m,c=_slopes(d,X,float(tau),period);L=np.diff(t)
    H=np.zeros((len(t)-1,4));i=j=0;eps=2e-15
    while i<len(d)-1 and j<len(t)-1:
        lo=max(d[i],t[j]);hi=min(d[i+1],t[j+1])
        if hi>lo+eps:
            H[j]+=X[i]*(hi-lo)+0.5*m[i]*((hi-c[i])**2-(lo-c[i])**2)
        if d[i+1]<t[j+1]-eps:i+=1
        elif t[j+1]<d[i+1]-eps:j+=1
        else:i+=1;j+=1
    return H/L[:,None]

def rhs(X,B): return X.T@B


def project(stage,H,B,target_rhs):
    # Independent oracle: full primal/dual KKT Newton solve for every component.
    alpha=A(stage['alpha']); beta=A(stage['beta']); L=B[:,0]; n=H.shape[0]
    state=np.empty_like(H); dual=np.empty((4,3))
    for c in range(4):
        y=H[:,c].copy(); lam=np.zeros(3)
        for it in range(60):
            if np.min(y)<=0: raise RuntimeError('lost positivity')
            phi=alpha[:,c]*np.log(y/H[:,c])+beta[:,c]*(y-H[:,c])
            stat=L*phi+B@lam
            cons=B.T@y-target_rhs[c]
            F=np.r_[stat,cons]
            fn=np.linalg.norm(F,np.inf)
            if fn<3e-14: break
            D=L*(alpha[:,c]/y+beta[:,c])
            K=np.zeros((n+3,n+3))
            K[np.arange(n),np.arange(n)]=D
            K[:n,n:]=B; K[n:,:n]=B.T
            step=np.linalg.solve(K,-F)
            sy=step[:n]; sl=step[n:]
            fac=1.0
            neg=sy<0
            if np.any(neg): fac=min(fac,0.90*float(np.min(-y[neg]/sy[neg])))
            fac=max(fac,1e-8)
            accepted=False
            for _ in range(20):
                yy=y+fac*sy; ll=lam+fac*sl
                if np.min(yy)>0:
                    pp=alpha[:,c]*np.log(yy/H[:,c])+beta[:,c]*(yy-H[:,c])
                    FF=np.r_[L*pp+B@ll,B.T@yy-target_rhs[c]]
                    if np.linalg.norm(FF,np.inf) <= (1-1e-4*fac)*fn:
                        accepted=True; break
                fac*=0.5
            if not accepted: raise RuntimeError('KKT line search failed')
            y=yy; lam=ll
        else: raise RuntimeError('KKT Newton did not converge')
        state[:,c]=y; dual[c]=lam
    return state,dual




def _edge_data(stage,H,B):
    """Independent dense-oracle edge weights and 4-by-4 edge matrices."""
    L=B[:,0]; Lv=np.roll(L,-1)
    strength=A(stage['edge_strength']); sens=A(stage['edge_sensitivity'])
    h=2*L*Lv/(L+Lv)
    w=strength*h*(1+sens*H[:,0]*np.roll(H[:,1],-1))
    return w,A(stage['edge_metric']),A(stage['edge_target'])


def _edge_force(stage,H,B,Y):
    w,R,target=_edge_data(stage,H,B)
    e=np.roll(Y-H,-1,axis=0)-(Y-H)-target
    v=w[:,None]*np.einsum('tcd,td->tc',R,e)
    return np.roll(v,1,axis=0)-v


def _curvature_data(stage,H,B):
    L=B[:,0]; Lu=np.roll(L,1); Lv=np.roll(L,-1)
    span=(Lu+2.0*L+Lv)/4.0
    strength=A(stage['curvature_strength']); sens=A(stage['curvature_sensitivity'])
    factor=1.0+sens*np.roll(H[:,2],1)*np.roll(H[:,3],-1)
    w=strength*span*factor
    return w,A(stage['curvature_metric']),A(stage['curvature_target']),A(stage['curvature_nonlinearity'])


def _curvature_force(stage,H,B,Y):
    w,R,target,gamma=_curvature_data(stage,H,B)
    d=Y-H
    r=np.roll(d,1,axis=0)-2.0*d+np.roll(d,-1,axis=0)-target
    z=np.einsum('tcd,td->tc',R,r)
    q=np.einsum('tc,tc->t',r,z)
    a=w[:,None]*(1.0+gamma*q)[:,None]*z
    return np.roll(a,-1,axis=0)-2.0*a+np.roll(a,1,axis=0)


def _curvature_dense_hessian(stage,H,B,Y):
    n=len(H); D=np.zeros((4*n,4*n)); w,R,target,gamma=_curvature_data(stage,H,B)
    d=Y-H
    r=np.roll(d,1,axis=0)-2.0*d+np.roll(d,-1,axis=0)-target
    for t in range(n):
        u=(t-1)%n; v=(t+1)%n
        z=R[t]@r[t]; q=float(r[t]@z)
        J=w[t]*((1.0+gamma[t]*q)*R[t]+2.0*gamma[t]*np.outer(z,z))
        ids=[u,t,v]; coeff=[1.0,-2.0,1.0]
        for ia,a in zip(ids,coeff):
            ii=np.arange(4*ia,4*ia+4)
            for ib,b in zip(ids,coeff):
                jj=np.arange(4*ib,4*ib+4)
                D[np.ix_(ii,jj)]+=a*b*J
    return D


def _edge_dense_hessian(stage,H,B):
    n=len(H); D=np.zeros((4*n,4*n)); w,R,_=_edge_data(stage,H,B)
    for t in range(n):
        v=(t+1)%n; ii=np.arange(4*t,4*t+4); jj=np.arange(4*v,4*v+4)
        a=w[t]*R[t]
        D[np.ix_(ii,ii)]+=a; D[np.ix_(jj,jj)]+=a
        D[np.ix_(ii,jj)]-=a; D[np.ix_(jj,ii)]-=a
    return D

def _stage2_bounds(stage,H):
    if 'bound_lower_ratio' not in stage:
        return np.full_like(H,-np.inf),np.full_like(H,np.inf)
    return A(stage['bound_lower_ratio'])*H,A(stage['bound_upper_ratio'])*H


def _full_stationarity(stage,H,B,Y,Lam):
    alpha=A(stage['alpha']);beta=A(stage['beta']);G=A(stage['component_coupling'])
    L=B[:,0];delta=Y-H
    phi=alpha*np.log(Y/H)+beta*delta+np.einsum('tcd,td->tc',G,delta)
    return L[:,None]*phi+B@Lam.T+_edge_force(stage,H,B,Y)+_curvature_force(stage,H,B,Y)


def _coupled_kkt(stage,H,B,Y,Lam,b,active_lo=None,active_hi=None):
    fs=_full_stationarity(stage,H,B,Y,Lam)
    fc=(Y.T@B-b).ravel()
    if active_lo is None:
        return np.r_[fs.ravel(),fc]
    active=active_lo|active_hi
    return np.r_[fs.ravel()[~active.ravel()],fc]


def _dense_primal_hessian(stage,H,B,Y):
    alpha=A(stage['alpha']);beta=A(stage['beta']);G=A(stage['component_coupling'])
    L=B[:,0];n=len(L)
    D=_edge_dense_hessian(stage,H,B)+_curvature_dense_hessian(stage,H,B,Y)
    for t in range(n):
        ids=np.arange(4*t,4*t+4)
        D[np.ix_(ids,ids)]+=L[t]*(G[t]+np.diag(alpha[t]/Y[t]+beta[t]))
    return D


def _solve_fixed_active(stage,H,B,target_rhs,active_lo,active_hi,Y0,lam0):
    n=len(H);lo,hi=_stage2_bounds(stage,H);active=active_lo|active_hi;free=~active.ravel()
    Y=Y0.copy();Y[active_lo]=lo[active_lo];Y[active_hi]=hi[active_hi]
    lam=lam0.copy()
    for it in range(60):
        F=_coupled_kkt(stage,H,B,Y,lam,target_rhs,active_lo,active_hi)
        fn=np.linalg.norm(F,np.inf)
        if fn<3e-14: break
        D=_dense_primal_hessian(stage,H,B,Y)
        # Equality rows ordered component-major as in Lam.ravel().
        E=np.zeros((4*n,12))
        for t in range(n):
            for c in range(4): E[4*t+c,3*c:3*c+3]=B[t]
        Dff=D[np.ix_(free,free)];Ef=E[free]
        K=np.block([[Dff,Ef],[Ef.T,np.zeros((12,12))]])
        z=np.linalg.solve(K,-F)
        dy=np.zeros(4*n);dy[free]=z[:free.sum()];dy=dy.reshape(n,4)
        dl=z[free.sum():].reshape(4,3)
        fac=1.0
        neg=(dy<0)&(~active)
        if np.any(neg):fac=min(fac,0.90*float(np.min(-Y[neg]/dy[neg])))
        up=(dy>0)&(~active)
        if np.any(up):fac=min(fac,0.90*float(np.min((hi[up]-Y[up])/dy[up])))
        dn=(dy<0)&(~active)
        if np.any(dn):fac=min(fac,0.90*float(np.min((lo[dn]-Y[dn])/dy[dn])))
        accepted=False
        for _ in range(28):
            yy=Y+fac*dy;ll=lam+fac*dl
            yy[active_lo]=lo[active_lo];yy[active_hi]=hi[active_hi]
            if yy.min()>0 and np.all(yy[~active]>lo[~active]) and np.all(yy[~active]<hi[~active]):
                Ft=_coupled_kkt(stage,H,B,yy,ll,target_rhs,active_lo,active_hi)
                if np.linalg.norm(Ft,np.inf)<fn*(1-1e-6*fac):
                    accepted=True;break
            fac*=0.5
        if not accepted: raise RuntimeError('oracle fixed-active line search')
        Y=yy;lam=ll
    else: raise RuntimeError('oracle fixed-active Newton failed')
    return Y,lam,_full_stationarity(stage,H,B,Y,lam)


_WARM={}

def project_coupled(stage,H,B,target_rhs):
    """Independent dense active-set solve for the bound-constrained stage 2."""
    # First solve the unconstrained problem when no bounds are present or to seed PDAS.
    if 'bound_lower_ratio' not in stage:
        n=len(H);Y=H.copy();lam=np.zeros((4,3))
        for it in range(50):
            F=_coupled_kkt(stage,H,B,Y,lam,target_rhs)
            fn=np.linalg.norm(F,np.inf)
            if fn<3e-14: break
            D=_dense_primal_hessian(stage,H,B,Y)
            E=np.zeros((4*n,12))
            for t in range(n):
                for c in range(4): E[4*t+c,3*c:3*c+3]=B[t]
            K=np.block([[D,E],[E.T,np.zeros((12,12))]])
            z=np.linalg.solve(K,-F)
            dy=z[:4*n].reshape(n,4);dl=z[4*n:].reshape(4,3)
            fac=1.0;neg=dy<0
            if np.any(neg):fac=min(fac,0.9*float(np.min(-Y[neg]/dy[neg])))
            accepted=False
            for _ in range(28):
                yy=Y+fac*dy;ll=lam+fac*dl
                if yy.min()>0 and np.linalg.norm(_coupled_kkt(stage,H,B,yy,ll,target_rhs),np.inf)<fn*(1-1e-6*fac):
                    accepted=True;break
                fac*=0.5
            if not accepted: raise RuntimeError('oracle unconstrained line search')
            Y=yy;lam=ll
        else: raise RuntimeError('oracle unconstrained KKT failed')
        return Y,lam
    lo,hi=_stage2_bounds(stage,H)
    wkey=(len(H),A(stage['bound_lower_ratio']).tobytes(),A(stage['bound_upper_ratio']).tobytes())
    cached=_WARM.get(wkey)
    if cached is not None:
        active_lo,active_hi=cached[0].copy(),cached[1].copy()
        Y=np.minimum(np.maximum(H,lo*(1+1e-9)),hi*(1-1e-9));lam=np.zeros((4,3))
        try:
            Y,lam,_=_solve_fixed_active(stage,H,B,target_rhs,active_lo,active_hi,Y,lam)
        except RuntimeError:
            cached=None
    if cached is None:
        st=dict(stage);st.pop('bound_lower_ratio');st.pop('bound_upper_ratio')
        Yu,Lu=project_coupled(st,H,B,target_rhs)
        active_lo=Yu<lo;active_hi=Yu>hi;Y=Yu;lam=Lu
    history=set();use_batch=True;last_good=None
    for it in range(600):
        try:
            Y,lam,stat=_solve_fixed_active(stage,H,B,target_rhs,active_lo,active_hi,Y,lam)
        except RuntimeError:
            if last_good is None: raise
            active_lo,active_hi,Y,lam=(z.copy() for z in last_good);use_batch=False
            Y,lam,stat=_solve_fixed_active(stage,H,B,target_rhs,active_lo,active_hi,Y,lam)
        last_good=(active_lo.copy(),active_hi.copy(),Y.copy(),lam.copy())
        active=active_lo|active_hi;free=~active
        vlo=np.where(free,(lo-Y)/np.maximum(1.0,np.abs(lo)),-np.inf)
        vhi=np.where(free,(Y-hi)/np.maximum(1.0,np.abs(hi)),-np.inf)
        badlo=np.where(active_lo,-stat,-np.inf);badhi=np.where(active_hi,stat,-np.inf)
        add=max(float(np.max(vlo)),float(np.max(vhi)))>2e-11
        drop=max(float(np.max(badlo)),float(np.max(badhi)))>2e-10
        if not add and not drop:
            _WARM[wkey]=(active_lo.copy(),active_hi.copy())
            return Y,lam
        state=hash((active_lo.tobytes(),active_hi.tobytes()))
        if use_batch and it<60 and state not in history:
            history.add(state)
            new_lo=active_lo.copy();new_hi=active_hi.copy()
            new_lo[vlo>2e-11]=True;new_hi[vhi>2e-11]=True
            new_lo[badlo>2e-10]=False;new_hi[badhi>2e-10]=False
            active_lo,active_hi=new_lo,new_hi
            continue
        history.add(state)
        if add:
            if float(np.max(vlo))>=float(np.max(vhi)): active_lo[np.unravel_index(int(np.argmax(vlo)),Y.shape)]=True
            else: active_hi[np.unravel_index(int(np.argmax(vhi)),Y.shape)]=True
        else:
            if float(np.max(badlo))>=float(np.max(badhi)): active_lo[np.unravel_index(int(np.argmax(badlo)),Y.shape)]=False
            else: active_hi[np.unravel_index(int(np.argmax(badhi)),Y.shape)]=False
    raise RuntimeError('oracle active-set failed')

def evaluate_probe(pr,Y1,Y2,B1,B2,e1,e2):
    d2=Y2-A(pr['final_reference']); d1=Y1-A(pr['stage1_reference'])
    v=0.5*float(pr['final_scale'])*np.sum(B2[:,0,None]*A(pr['final_weight'])*d2*d2)
    v+=0.5*float(pr['stage1_scale'])*np.sum(B1[:,0,None]*A(pr['stage1_weight'])*d1*d1)
    v+=0.5*float(pr['mesh1_scale'])*np.sum(A(pr['mesh1_weight'])*e1*e1)
    v+=0.5*float(pr['mesh2_scale'])*np.sum(A(pr['mesh2_weight'])*e2*e2)
    return float(v)


def solve(case,vec=None):
    period=float(case['period']); S,e1,e2=unpack(case,vec)
    f0=A(case['source']['faces']); B0=basis_rows(f0,period)
    f1=adaptive_faces(case['stage1'],e1,period,f0,S); B1=basis_rows(f1,period)
    H1=map_state(f0,f1,S,case['stage1']['reconstruction_tau'],period); Y1,L1=project(case['stage1'],H1,B1,rhs(S,B0))
    f2=adaptive_faces(case['stage2'],e2,period,f1,Y1); B2=basis_rows(f2,period)
    H2=map_state(f1,f2,Y1,case['stage2']['reconstruction_tau'],period); Y2,L2=project_coupled(case['stage2'],H2,B2,rhs(Y1,B1))
    vals=[evaluate_probe(p,Y1,Y2,B1,B2,e1,e2) for p in case['probes']]
    return {'Y1':Y1,'L1':L1,'Y2':Y2,'L2':L2,'values':vals}


def kkt_residual(stage,H,B,Y,Lam,target_rhs):
    if 'component_coupling' in stage:
        if 'bound_lower_ratio' not in stage:
            return float(np.max(np.abs(_coupled_kkt(stage,H,B,Y,Lam,target_rhs))))
        lo,hi=_stage2_bounds(stage,H)
        tol=2e-8
        active_lo=np.abs(Y-lo)<=tol*np.maximum(1.0,np.abs(lo))
        active_hi=np.abs(Y-hi)<=tol*np.maximum(1.0,np.abs(hi))
        stat=_full_stationarity(stage,H,B,Y,Lam)
        free=~(active_lo|active_hi)
        vals=[]
        if np.any(free): vals.append(np.max(np.abs(stat[free])))
        if np.any(active_lo): vals.append(max(0.0,float(np.max(-stat[active_lo]))))
        if np.any(active_hi): vals.append(max(0.0,float(np.max(stat[active_hi]))))
        cons=np.max(np.abs(Y.T@B-target_rhs)); vals.append(float(cons))
        vals.append(float(np.max(np.maximum(lo-Y,0.0))))
        vals.append(float(np.max(np.maximum(Y-hi,0.0))))
        return max(vals)

    alpha=A(stage['alpha']); beta=A(stage['beta']); L=B[:,0]
    stat=[]; cons=[]
    for c in range(4):
        phi=alpha[:,c]*np.log(Y[:,c]/H[:,c])+beta[:,c]*(Y[:,c]-H[:,c])
        stat.append(L*phi+B@Lam[c])
        cons.append(B.T@Y[:,c]-target_rhs[c])
    return max(float(np.max(np.abs(np.asarray(stat)))),float(np.max(np.abs(np.asarray(cons)))))
