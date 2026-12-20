#!/usr/bin/env python3
"""Referee item 6. Adversarial chordal 1-Lipschitz f on S^3 against Var_{mu_A}(f) <= kappa_perp(rho)=I2/(rho I1).
Three independent attacks; verdicts from data.
 A. Exact 1-D LP on zonal f(x1): chordal constraint |f(t)-f(t')| <= 2|sin((t-t')/2)| in the polar angle.
 B. 2-variable LP: f(x1,x2), (x1,x2) has density uniform-on-disk * exp(rho x1) under the S^3 vMF law; orbit distance sqrt(dx1^2+dx2^2+(r-r')^2), r=sqrt(1-x1^2-x2^2).
 C. Full S^3: McShane family f=min_i(c_i+|x-p_i|), p_i in R^4, projected-subgradient ascent on a 64000-point tensor quadrature.
 Sanity: the geodesic function theta at rho=0 has variance pi^2/12-1/2=0.3225>1/4, so the chordal metric is what makes 1/4 possible.
Convex maximisation by linearisation (Frank-Wolfe): each LP step is exact, variance is monotone, global optimum not guaranteed; hence many starts."""
import numpy as np, scipy.special as sp, scipy.optimize as so, sys, time
from numpy.polynomial.legendre import leggauss
rng=np.random.default_rng(303)
kperp=lambda r: (sp.ive(2,r)/(r*sp.ive(1,r))) if r>0 else 0.25
def var(f,w):
    w=w/w.sum(); m=(w*f).sum(); return (w*(f-m)**2).sum()

def lp_step(c,D):
    """maximise sum c_i f_i s.t. f_i-f_j<=D_ij, sum f =0. c sums to ~0. Sparse all-pairs constraints."""
    n=len(c); iu=np.where(~np.eye(n,dtype=bool))
    m=len(iu[0])
    import scipy.sparse as ss
    A=ss.csr_matrix((np.r_[np.ones(m),-np.ones(m)],(np.r_[np.arange(m),np.arange(m)],np.r_[iu[0],iu[1]])),shape=(m,n))
    r=so.linprog(-c,A_ub=A,b_ub=D[iu],A_eq=np.ones((1,n)),b_eq=[0],bounds=(None,None),method='highs')
    if r.status!=0: raise RuntimeError(r.message)
    return r.x

def fw(w,D,starts,iters=12):
    w=w/w.sum(); best=-1; bestf=None
    for f0 in starts:
        f=f0.copy(); v=var(f,w)
        for _ in range(iters):
            c=w*(f-(w*f).sum())
            g=lp_step(c-c.mean(),D)
            vn=var(g,w)
            if vn<=v+1e-12: break
            f,v=g,vn
        if v>best: best,bestf=v,f
    return best,bestf

# ------------------------------------------------- A. zonal
print("A. zonal LP (theta grid n=120), max Var over chordal-1-Lip f(theta); compare kappa_perp and Var(x1)")
gt,wt=leggauss(120); th=(gt+1)*np.pi/2; wt=wt*np.pi/2
Dz=np.abs(2*np.sin((th[:,None]-th[None,:])/2))
okA=True; rowsA=[]
for rho in (0.0,0.5,1,2,3,4,6,10):
    w=wt*np.sin(th)**2*np.exp(rho*np.cos(th))
    st=[np.cos(th),2*np.sin(th/2),np.abs(np.cos(th)),np.minimum(th,np.pi-th),np.sin(th)]
    v,f=fw(w,Dz,st)
    k=kperp(rho); vx1=var(np.cos(th),w)
    rowsA.append((rho,v,vx1,k)); okA&=v<=k*(1+1e-3)
    print(f"  rho={rho:<5} maxVar_zonal={v:.6f}  Var(x1)={vx1:.6f}  kappa_perp={k:.6f}  ratio={v/k:.5f}")
print("VERDICT A zonal LP stays below kappa_perp:", "PASS" if okA else "FAIL")

# ------------------------------------------------- B. disk reduction
print("B. two-variable LP on a disk grid")
def disk_grid(nr=9,nphi=20):
    gr,wr=leggauss(nr); r=np.sqrt((gr+1)/2); wr=wr/2  # r^2 uniform => area weight
    ph=2*np.pi*(np.arange(nphi)+0.5)/nphi
    X=[];W=[]
    for ri,wi in zip(r,wr):
        for p in ph:
            X.append((ri*np.cos(p),ri*np.sin(p))); W.append(wi/nphi)
    return np.array(X),np.array(W)
X,Wd=disk_grid()
rr=np.sqrt(np.maximum(1-(X**2).sum(1),0))
P3=np.c_[X,rr]
Dd=np.sqrt(((P3[:,None,:]-P3[None,:,:])**2).sum(-1))
print("  grid size",len(X))
okB=True
t0=time.time()
for rho in (0.0,2.0,4.0):
    w=Wd*np.exp(rho*X[:,0])
    st=[X[:,1],X[:,0],np.abs(X[:,1]),np.sqrt(((P3-np.array([0,1,0]))**2).sum(1)),np.sqrt(((P3-np.array([0.3,0.3,0.9]))**2).sum(1)),np.minimum(np.abs(X[:,0]),np.abs(X[:,1])),rng.normal(size=len(X))*0.1]
    v,f=fw(w,Dd,st,iters=8)
    k=kperp(rho); vc=var(X[:,1],w)
    okB&=v<=k*(1+0.03)
    print(f"  rho={rho:<4} maxVar={v:.6f}  discrete Var(x2)={vc:.6f}  kappa_perp={k:.6f}  maxVar/discrete Var(x2)={v/vc:.5f}  ({time.time()-t0:.0f}s)")
print("VERDICT B (allowing 3 percent discretisation slack) :", "PASS" if okB else "FAIL")

# ------------------------------------------------- C. full S^3, McShane family
print("C. full S^3: f=min_i(c_i+|x-p_i|), projected subgradient ascent")
n1,n2,n3=26,26,40
g1,w1=leggauss(n1); t1=(g1+1)*np.pi/2; w1=w1*np.pi/2
g2,w2=leggauss(n2); t2=(g2+1)*np.pi/2; w2=w2*np.pi/2
t3=2*np.pi*(np.arange(n3)+0.5)/n3; w3=np.full(n3,2*np.pi/n3)
T1,T2,T3=np.meshgrid(t1,t2,t3,indexing='ij')
Wq=(np.outer(w1*np.sin(t1)**2,w2*np.sin(t2))[:,:,None]*w3[None,None,:]).ravel()
Xq=np.c_[np.cos(T1).ravel(),(np.sin(T1)*np.cos(T2)).ravel(),(np.sin(T1)*np.sin(T2)*np.cos(T3)).ravel(),(np.sin(T1)*np.sin(T2)*np.sin(T3)).ravel()]
print("  quadrature points",len(Xq),"Var_sigma(x2)=",var(Xq[:,1],Wq))
def ascend(rho,m=16,steps=220,lr=0.25,seed=0):
    r=np.random.default_rng(seed); w=Wq*np.exp(rho*Xq[:,0]); w=w/w.sum()
    p=r.normal(size=(m,4))*r.uniform(0.3,1.2,size=(m,1)); c=r.normal(size=m)*0.3
    best=-1;bp=None;bc=None
    for it in range(steps):
        d=np.sqrt(((Xq[:,None,:]-p[None,:,:])**2).sum(-1))
        vals=c[None,:]+d; a=vals.argmin(1); f=vals[np.arange(len(Xq)),a]
        mean=(w*f).sum(); v=(w*(f-mean)**2).sum()
        if v>best: best,bp,bc=v,p.copy(),c.copy()
        g=2*w*(f-mean)
        gc=np.bincount(a,weights=g,minlength=m)
        gp=np.zeros((m,4)); dirs=(p[a]-Xq)/np.maximum(d[np.arange(len(Xq)),a],1e-9)[:,None]
        for j in range(4): gp[:,j]=np.bincount(a,weights=g*dirs[:,j],minlength=m)
        s=lr/(1+it/150)
        c=c+s*gc; p=p+s*gp
    return best
okC=True; bestratio=0
for rho in (0.0,1.0,2.0,3.0,4.0):
    k=kperp(rho); vs=[ascend(rho,seed=s,m=m) for s,m in zip(range(6),(4,8,16,16,32,32))]
    b=max(vs); bestratio=max(bestratio,b/k); okC&=b<=k*(1+2e-3)
    print(f"  rho={rho:<4} best Var over 6 starts={b:.6f}  kappa_perp={k:.6f}  ratio={b/k:.5f}   all={[round(x,4) for x in vs]}")
print("VERDICT C:", "PASS" if okC else "FAIL", " max ratio",round(bestratio,5))
# ------------------------------------------------- sanity
w=wt*np.sin(th)**2
print("Sanity: geodesic function theta at rho=0, Var=",var(th,w)," pi^2/12-1/2=",np.pi**2/12-.5)
