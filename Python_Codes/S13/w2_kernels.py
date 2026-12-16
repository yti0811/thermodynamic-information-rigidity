import numpy as np
from scipy.linalg import svd
from scipy.optimize import minimize,nnls

def means(a,g):
    z=a.copy()
    for k in np.unique(g): z[g==k]=a[g==k].mean(axis=0)
    return z

def null(A,rtol=1e-10):
    u,s,vt=svd(A,full_matrices=True); rank=int(np.sum(s>s[0]*rtol)) if len(s) and s[0]>0 else 0
    return vt[rank:].T,rank,s

def envelope(M,c,q,delta,nw):
    # M is augmented objective matrix; delta is loss-equivalent meV/atom
    _,s,vt=svd(M,full_matrices=False); rank=int(np.sum(s>s[0]*1e-10)); cv=vt@c
    if np.linalg.norm(cv[rank:])>1e-8*max(np.linalg.norm(c),1e-12): return np.inf,0.,None
    z=float(np.sum((cv[:rank]/s[:rank])**2));
    if z==0: return 0., (0. if q==0 else np.inf),np.zeros(len(c))
    eps=nw*delta**2; v=vt[:rank].T@(cv[:rank]/s[:rank]**2)*np.sqrt(eps/z)
    return np.sqrt(eps*z),q*q/z,v

def interval(Bs,rs,c,q):
    """Bounds for ||B_i v+r_i|| <=1, displacement v from common fit.
    Whiten stacked B, explicitly detect unbounded target; primal SLSQP,
    independent weak-duality upper bound from positive dual multipliers.
    """
    stack=np.vstack(Bs); _,s,vt=svd(stack,full_matrices=False); rank=int(np.sum(s>s[0]*1e-10)); vn=vt[rank:].T
    nproj=vn@(vn.T@c)
    if np.linalg.norm(nproj)>1e-8*max(np.linalg.norm(c),1e-12):
        w=nproj/np.linalg.norm(nproj)
        return dict(lo=-np.inf,hi=np.inf,lo_outer=-np.inf,hi_outer=np.inf,status='unbounded',rank=rank,max_violation=0.,dual_gap=0.,null_residual=float(np.max(abs(stack@w))),null_target=float(c@w)),w,w
    V=vt[:rank].T/s[:rank]; cc=V.T@c; norm=np.linalg.norm(cc)
    if norm<1e-13: return dict(lo=q,hi=q,lo_outer=q,hi_outer=q,status='fixed',rank=rank,max_violation=0.,dual_gap=0.,null_residual=0.,null_target=0.),np.zeros(len(c)),np.zeros(len(c))
    bs=[b@V for b in Bs]; H=np.array([b.T@b for b in bs]); h=np.array([b.T@r for b,r in zip(bs,rs)]); k=np.array([r@r-1 for r in rs]);
    def g(z): return np.einsum('j,ijk,k->i',z,H,z)+2*h@z+k
    def jac(z): return 2*(np.einsum('ijk,k->ij',H,z)+h)
    def side(sign):
        f=sign*cc/norm
        res=minimize(lambda z:-f@z,np.zeros(rank),jac=lambda z:-f,constraints=[{'type':'ineq','fun':lambda z:-g(z),'jac':lambda z:-jac(z)}],method='SLSQP',options={'ftol':1e-12,'maxiter':400})
        z=res.x; violation=max(0.,float(max(g(z))));
        # Dual certificate: Lagrangian with nonnegative multipliers. Strictly positive floor makes H_lam PD in whitened space.
        active=g(z)>-1e-5
        lam=np.full(len(Bs),1e-10)
        if active.any(): lam[active]+=nnls(jac(z)[active].T,f)[0]
        def dual(l):
            M=np.einsum('i,ijk->jk',l,H); a=f-2*l@h; zz=np.linalg.solve(M,a/2)
            return float(-l@k+a@zz/2),-g(zz) # derivative of upper bound = -g(z_lam)
        # evaluate dual independently, optionally refine; positive floor enforces valid weak bound.
        try:
            ub=dual(lam)[0]
            opt=minimize(lambda l:dual(l),lam,jac=True,bounds=[(1e-10,None)]*len(lam),method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-10,'maxiter':250})
            ub=min(ub,dual(opt.x)[0])
        except (np.linalg.LinAlgError,ValueError): ub=np.inf
        val=float(f@z); gap=max(0.,(ub-val)*norm)
        ok=violation<=2e-7 and ub>=val-1e-7 and gap<=max(1e-4,1e-6*abs(val*norm))
        return val*norm,ub*norm,V@z,violation,gap,ok,str(res.message)
    plus,up,vp,ep,gp,op,mp=side(1); minus,um,vm,em,gm,om,mm=side(-1)
    return dict(lo=q-minus,hi=q+plus,lo_outer=q-um,hi_outer=q+up,status='certified_numeric' if op and om else 'review',rank=rank,max_violation=max(ep,em),dual_gap=max(gp,gm),null_residual=float(np.linalg.norm(stack@vn)) if vn.size else 0.,null_target=float(np.linalg.norm(nproj)),message_lo=mm,message_hi=mp),vm,vp