#!/usr/bin/env python3
"""Referee items 3, 5, 7, 9. Exact d=2 torus Wilson loops and N_t=1 Polyakov correlators against Theorem 1(b) and Corollary; x=y counterexample;
Lemma comp Lipschitz test on a ring; Griffiths test; Z_2 comparison thresholds. No Monte Carlo. Verdicts from data."""
import numpy as np, mpmath as mp, scipy.special as sp, itertools
from numpy.polynomial.legendre import leggauss
mp.mp.dps=40
FAILS=[]
def verdict(n,ok,d=""):
    print(("PASS  " if ok else "FAIL  ")+n+("  "+d if d else ""))
    if not ok: FAILS.append(n)

# ---------- walk sums
def Gtorus(beta,L,r):
    """d=2: sum_xi G(r+xi) on Z/LZ, exact: geometric series of the 1D Green function"""
    m=mp.acosh(1/(2*beta)); pref=1/(2*beta*mp.sinh(m))
    # sum over j of e^{-m|r+Lj|}
    s=mp.nsum(lambda j: mp.e**(-m*abs(r+L*j)),[-mp.inf,mp.inf])
    return pref*s
def tilt(beta,d,r,two=False):
    m=mp.acosh(1/(2*beta)-(d-2)); best=mp.inf
    for i in range(1,800):
        a=m*i/800; q=beta*(2*mp.cosh(a)+2*(d-2))
        if q<1:
            best=min(best,(2 if two else 1)*mp.e**(-a*r)*q/(1-q))
    return best

# ---------- A. exact d=2 torus loops: <W>=1/2 sum_l d_l t_l^{A1} sum_{j=l+-1/2} t_j^{A2}/d_j / sum_j t_j^{A1+A2}
def wloop(x,L,R,T,J=60):
    A1=R*T; A2=L*L-A1
    t=[2*mp.besseli(n,x)/x for n in range(1,J+2)]   # index n-1 = 2j, n=2j+1=d_j
    d=[n for n in range(1,J+2)]
    num=mp.mpf(0)
    for i in range(J):   # l index i: d_l=i+1
        inner=mp.mpf(0)
        if i+1<=J: inner+=t[i+1]**A2/d[i+1]
        if i-1>=0: inner+=t[i-1]**A2/d[i-1]
        num+=d[i]*t[i]**A1*inner
    den=sum(t[i]**(A1+A2) for i in range(J))
    return num/den/2
# control: L large recovers I2/I1^{RT}
x=mp.mpf('0.7'); ctrl=wloop(x,20,2,3)/(mp.besseli(2,x)/mp.besseli(1,x))**6
verdict("exact torus formula reduces to (I2/I1)^(RT) for large L",abs(ctrl-1)<1e-20,f"ratio={mp.nstr(ctrl,12)}")
worst=0;cells=0;bite=0;viol=[]
for bW in [mp.mpf(k)/10 for k in range(1,20)]:
    beta=bW/4
    for L in range(2,11):
        for R in range(1,L//2+1):
            G=Gtorus(beta,L,R)
            for T in range(1,L+1):
                w=abs(wloop(bW,L,R,T)); bd=(mp.sqrt(2)*G)**T; cells+=1
                if bd<1: bite+=1
                ratio=w/bd; worst=max(worst,ratio)
                if ratio>1: viol.append((float(bW),L,R,T,float(w),float(bd)))
verdict("Theorem 1(b), exact d=2 torus, all L<=10, R<=L/2, T<=L, beta_W grid",not viol,f"cells={cells} nontrivial(bound<1)={bite} max |W|/bound={mp.nstr(worst,6)} viol={viol[:5]}")

# ---------- B. exact N_t=1 Polyakov correlator, d=2, ring of L sites
g,w=leggauss(400); th=(g+1)*np.pi/2; w=w*np.pi/2; D=w*(2/np.pi)*np.sin(th)**2
def kern(bW):
    a=bW*np.sin(th)[:,None]*np.sin(th)[None,:]
    s=np.where(np.abs(a)>1e-12,np.sinh(a)/np.where(np.abs(a)>1e-12,a,1),1.0)
    return np.exp(bW*np.cos(th)[:,None]*np.cos(th)[None,:])*s
def poly(bW,L,r):
    K=kern(bW); S=np.sqrt(D); A=(S[:,None]*K*S[None,:])
    c=np.cos(th)
    Ar=np.linalg.matrix_power(A,r); Ars=np.linalg.matrix_power(A,L-r)
    if r==0:
        Z=np.trace(np.linalg.matrix_power(A,L)); return np.trace(np.diag(c)@np.diag(c)@np.linalg.matrix_power(A,L))/Z
    Z=np.trace(np.linalg.matrix_power(A,L))
    return np.trace(np.diag(c)@Ar@np.diag(c)@Ars)/Z
# control: L large in d=2 N_t=1 gives lim P correlator ~ (exact character) c1(bW)^{r}: rate = I2/I1
c_=poly(0.8,40,5)/poly(0.8,40,4)
verdict("N_t=1 d=2 correlator decays at the exact rate I2/I1",abs(c_-float(mp.besseli(2,0.8)/mp.besseli(1,0.8)))<1e-8,f"{c_:.10f}")
worst=0;viol=[];bite=0;cells=0;worstt=0
for bW in (0.1,0.2,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,1.95):
    beta=mp.mpf(bW)/4
    for L in range(2,13):
        for r in range(1,L//2+1):
            for sgn in (1,-1):
                c=abs(poly(sgn*bW,L,r)); b=float(mp.sqrt(2)*Gtorus(beta,L,r)); tb=2**.5*float(tilt(beta,2,r,two=True))
                cells+=1; bite+=b<1
                worst=max(worst,c/b); worstt=max(worstt,c/tb)
                if c>b or c>tb: viol.append((bW,L,r,sgn,c,b,tb))
verdict("Corollary Polyakov N_t=1 exact d=2: pre-tilt and tilted bounds, x != y",not viol,f"cells={cells} nontrivial={bite} max ratio pre-tilt={worst:.4f}, tilted={worstt:.4f}")
# ---------- C. x=y counterexample to Corollary as printed (no x != y hypothesis)
for bW in (0.04,0.1,0.2,0.4):
    beta=mp.mpf(bW)/4
    lhs=poly(bW,6,0); rhs=float(2**.5*tilt(beta,2,0,two=True))
    print(f"   x=y, N_t=1, d=2, L=6, beta_W={bW}: exact <(1/2 Tr P)^2>={lhs:.5f}  printed bound inf_a 2 sqrt2 q/(1-q)={rhs:.5f}  violated={lhs>rhs}")
print("   (Corollary states r is 'the largest coordinate distance' and never excludes x=y; r=0 fails at small beta)")

# ---------- D. Lemma comp on a 3-ring: exact Lipschitz constant of m(u)=E[u_x | u_y=u] against h_x
def gridS3(n1,n2,n3):
    g1,w1=leggauss(n1); t1=(g1+1)*np.pi/2; w1=w1*np.pi/2
    g2,w2=leggauss(n2); t2=(g2+1)*np.pi/2; w2=w2*np.pi/2
    t3=2*np.pi*(np.arange(n3)+0.5)/n3; w3=np.full(n3,2*np.pi/n3)
    T1,T2,T3=np.meshgrid(t1,t2,t3,indexing='ij')
    W=(np.outer(w1*np.sin(t1)**2,w2*np.sin(t2))[:,:,None]*w3[None,None,:]).ravel()
    X=np.c_[np.cos(T1).ravel(),(np.sin(T1)*np.cos(T2)).ravel(),(np.sin(T1)*np.sin(T2)*np.cos(T3)).ravel(),(np.sin(T1)*np.sin(T2)*np.sin(T3)).ravel()]
    return X,W/W.sum()
Xq,Wq=gridS3(24,24,36)
rng=np.random.default_rng(55)
def L_(q):
    a,x,y,z=q; return np.array([[a,-x,-y,-z],[x,a,-z,y],[y,z,a,-x],[z,-y,x,a]])
def R_(q):
    a,x,y,z=q; return np.array([[a,-x,-y,-z],[x,a,z,-y],[y,-z,a,x],[z,y,-x,a]])
def rq():
    v=rng.normal(size=4); return v/np.linalg.norm(v)
def rG(): return L_(rq())@R_(rq()*np.array([1,-1,-1,-1.]))
def g3(s): s=np.maximum(s,1e-9); return 2*sp.ive(1,s)/s*np.exp(s)
def mfun(J,G12,G23,G31,u):
    # law of u_x given u_y=u on the triangle x(1), y(2), w(3)
    A=J*(Xq@G31.T+ (G23.T@u)[None,:]); s=np.linalg.norm(A,axis=1)
    dens=Wq*np.exp(J*(Xq@(G12@u)))*g3(s)
    return (dens[:,None]*Xq).sum(0)/dens.sum()
res=[]
for bW in (0.1,0.4,0.8,1.2,1.6,1.9):
    beta=bW/4; J=bW; h=beta/(1-beta)
    best=0
    for trial in range(60):
        G=(rG(),rG(),rG()) if trial else (np.eye(4),np.eye(4),np.eye(4))
        for pair in range(25):
            u=rq();
            if pair%2: v=u+0.02*rng.normal(size=4)
            else: v=rq()
            v=v/np.linalg.norm(v)
            d=np.linalg.norm(u-v)
            if d<1e-6: continue
            best=max(best,np.linalg.norm(mfun(J,*G,u)-mfun(J,*G,v))/d)
    res.append((bW,best,h,best/h)); print(f"   ring L=3: beta_W={bW}  sup Lipschitz of m={best:.6f}  h_x=|beta|/(1-|beta|)={h:.6f} ratio={best/h:.4f}")
verdict("Lemma comp, exact 3-ring, sampled gauge fields: Lip(m) <= h_x",all(r[1]<=r[2]*(1+1e-6) for r in res))

# ---------- E. Griffiths for Z_2 gauge theory on a small complex with random-sign couplings
def z2test(trials=300):
    # 2x2 planar complex with 4 plaquettes open boundary, 12 links; W=central 2x1 rectangle boundary
    links={}
    def lk(a,b):
        k=tuple(sorted((a,b)));  return links.setdefault(k,len(links))
    plaq=[]
    for i in range(2):
        for j in range(2):
            p=[(i,j),(i+1,j),(i+1,j+1),(i,j+1)]; plaq.append([lk(p[k],p[(k+1)%4]) for k in range(4)])
    n=len(links); confs=np.array(list(itertools.product([1,-1],repeat=n)))
    Pv=np.array([confs[:,p].prod(1) for p in plaq]).T
    wl=confs[:,plaq[0]].prod(1)*confs[:,plaq[1]].prod(1)
    r=np.random.default_rng(9); worst=-1
    for _ in range(trials):
        J=r.normal(size=4)*r.uniform(0.1,1.5)
        a=np.exp((Pv*J).sum(1)); b=np.exp((Pv*np.abs(J)).sum(1))
        wa=(a*wl).sum()/a.sum(); wb=(b*wl).sum()/b.sum()
        worst=max(worst,abs(wa)-wb)
    return worst
verdict("Griffiths: |<sigma_l>_J| <= <sigma_l>_{|J|} on a small Z_2 complex",z2test()<=1e-12)

# ---------- F. Z_2 comparison thresholds
Kc3=mp.mpf('0.2216546'); Kc4=mp.mpf('0.1496947'); Kc2=mp.log(1+mp.sqrt(2))/2
print("   d   Theorem 1    Ising(Z^(d-1)) slab+GKS   ratio   Z2 d=3 dual (Lebowitz-Pfister route)   ratio")
print(f"   3   {1.0:.4f}      {mp.nstr(Kc2,6)}                 {mp.nstr(1/Kc2,4)}     {mp.nstr(mp.log(mp.coth(Kc3))/2,6)}                               {mp.nstr(1/(mp.log(mp.coth(Kc3))/2),4)}")
print(f"   4   {2/3:.4f}      {mp.nstr(Kc3,6)}                 {mp.nstr((mp.mpf(2)/3)/Kc3,4)}")
print(f"   5   {0.5:.4f}      {mp.nstr(Kc4,6)}                 {mp.nstr(mp.mpf(1)/2/Kc4,4)}")
tanh_check=all(mp.besseli(2,x)/mp.besseli(1,x)<=mp.tanh(x) for x in [mp.mpf(k)/10 for k in range(1,80)])
verdict("d=2 exact: I2/I1(x) <= tanh(x), consistent with |W_SU2(beta_W)| <= W_Z2(J=beta_W)",tanh_check)
print("\nOVERALL:", "ALL PASS" if not FAILS else "FAILURES: "+"; ".join(FAILS))
