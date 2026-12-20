#!/usr/bin/env python3
"""Referee item 7. Exact (quadrature, no Monte Carlo) slab two-point operator against the bound of Lemma phi.
Phi(X)=E[U_x X U_y^*] as a 4x4 complex matrix on M_2(C); operator norm = largest singular value in an HS-orthonormal basis.

Systems (every sum over bonds carries its own Gamma in SO(4), Gamma v = B v B'^*):
 S1  2 sites, double bond (d=2, L=2): weight exp(<u, M v>), M=J(G1+G2). Exact 6-dim integral by a tensor grid.
 S2  3-site ring (d=2, L=3): integrate the third site in closed form, 6-dim grid over (u1,u2).
 S3  4-site 2x2 torus (d=3, L=2), double bonds: sites 1,2,3,4 with 1~2,1~3,2~4,3~4; integrate 2 and 3 in closed form; correlators (1,4) diagonal and (1,2) neighbour.
Adversarial search over the gauge fields at low resolution, then re-evaluated at high resolution.
Bound: sqrt2 * sum_xi G_beta(x-y+xi) (means vanish on the torus: checked).
The norm can never exceed 1, so the test bites only where the bound is below 1: reported as 'bites'."""
import numpy as np, scipy.special as sp, sys, time
from numpy.polynomial.legendre import leggauss
rng=np.random.default_rng(404)
sig=[np.eye(2,dtype=complex),1j*np.array([[0,1],[1,0]],dtype=complex),1j*np.array([[0,-1j],[1j,0]],dtype=complex),1j*np.array([[1,0],[0,-1]],dtype=complex)]
basisHS=[s/np.sqrt(2) for s in sig]  # HS-orthonormal basis of M_2(C)
# E_ij superoperators: L_ij = (e_i X e_j^*) in the HS basis
SUP=np.zeros((4,4,4,4),dtype=complex)
for i in range(4):
    for j in range(4):
        for a in range(4):
            Y=sig[i]@basisHS[a]@sig[j].conj().T
            for b in range(4):
                SUP[i,j,b,a]=np.trace(basisHS[b].conj().T@Y)
def phi_from_tensor(C):
    P=np.einsum('ij,ijba->ba',C,SUP); return P
def opnorm(C): return np.linalg.norm(phi_from_tensor(C),2)

def grid_s3(n1,n2,n3):
    g1,w1=leggauss(n1); t1=(g1+1)*np.pi/2; w1=w1*np.pi/2
    g2,w2=leggauss(n2); t2=(g2+1)*np.pi/2; w2=w2*np.pi/2
    t3=2*np.pi*(np.arange(n3)+0.5)/n3; w3=np.full(n3,2*np.pi/n3)
    T1,T2,T3=np.meshgrid(t1,t2,t3,indexing='ij')
    W=(np.outer(w1*np.sin(t1)**2,w2*np.sin(t2))[:,:,None]*w3[None,None,:]).ravel()
    X=np.c_[np.cos(T1).ravel(),(np.sin(T1)*np.cos(T2)).ravel(),(np.sin(T1)*np.sin(T2)*np.cos(T3)).ravel(),(np.sin(T1)*np.sin(T2)*np.sin(T3)).ravel()]
    return X,W/W.sum()

def qmat(b,bp):
    """Gamma as a 4x4 real matrix: v -> B v B'^*, b,bp unit quaternions"""
    def L(q):
        a,x,y,z=q
        return np.array([[a,-x,-y,-z],[x,a,-z,y],[y,z,a,-x],[z,-y,x,a]])
    def R(q):
        a,x,y,z=q
        return np.array([[a,-x,-y,-z],[x,a,z,-y],[y,-z,a,x],[z,y,-x,a]])
    bpc=bp*np.array([1,-1,-1,-1.])
    return L(b)@R(bpc)
def rq():
    x=rng.normal(size=4); return x/np.linalg.norm(x)
def rG(): return qmat(rq(),rq())

def g3(s): # integral exp(<A,u>) dsigma = 2 I1(s)/s, in log form with scale
    s=np.maximum(s,1e-9); return 2*sp.ive(1,s)/s*np.exp(s)
def mean_coef(s):
    s=np.maximum(s,1e-9); return sp.ive(2,s)/sp.ive(1,s)/s  # E[u]=A * coef

def E_S1(J,G1,G2,X,W):
    M=J*(G1+G2); MX=X@M.T  # (M v) for v in X; <u,Mv>= u.(M v)
    # integrate out u in closed form given v: Z(v)=g3(|Mv|), E[u|v]=Mv*coef
    s=np.linalg.norm(MX,axis=1); Z=g3(s); coef=mean_coef(s)
    wt=W*Z; wt/=wt.sum()
    C=np.einsum('n,ni,nj->ij',wt*coef,MX,X)
    return C
def E_S2(J,G12,G23,G31,X,W):
    # u1,u2 on grid (N^2 too big): use u2 on grid, u1 by inner grid. Use chunked double sum
    N=len(X); C=np.zeros((4,4)); Ztot=0
    for a in range(0,N,4000):
        xa=X[a:a+4000]; wa=W[a:a+4000]
        # A3 given u1,u2: J(G31 u1 + G23^T u2); pair weight exp(J u1.G12 u2)
        u1=X;
        p=np.exp(J*(u1@G12@xa.T))              # N x n
        A=J*((u1@G31.T)[:,None,:]+(xa@G23)[None,:,:])  # N x n x 4
        s=np.linalg.norm(A,axis=2); f=g3(s)*p*(W[:,None]*wa[None,:])
        Ztot+=f.sum(); C+=np.einsum('nm,ni,mj->ij',f,u1,xa)
    return C/Ztot
def E_S3(J,Gs,X,W,pair='diag'):
    # sites a(1),b(2),c(3),d(4); bonds a-b:(G1,G2), a-c:(G3,G4), b-d:(G5,G6), c-d:(G7,G8)
    G1,G2,G3,G4,G5,G6,G7,G8=Gs
    Mab=J*(G1+G2); Mac=J*(G3+G4); Mbd=J*(G5+G6); Mcd=J*(G7+G8)  # <u_a,M u_b> etc, <u_b,M u_d>, <u_c,M u_d>
    N=len(X); C=np.zeros((4,4)); Z=0
    for k in range(0,N,3000):
        xd=X[k:k+3000]; wd=W[k:k+3000]
        Ab=(X@Mab)[:,None,:]+(xd@Mbd.T)[None,:,:]    # field on b from a and d: N x n x 4
        Ac=(X@Mac)[:,None,:]+(xd@Mcd.T)[None,:,:]
        sb=np.linalg.norm(Ab,axis=2); sc=np.linalg.norm(Ac,axis=2)
        f=g3(sb)*g3(sc)*(W[:,None]*wd[None,:])
        Z+=f.sum()
        if pair=='diag':
            C+=np.einsum('nm,ni,mj->ij',f,X,xd)
        else: # (a,b): E[u_a u_b^T] with E[u_b|a,d]=Ab*coef
            cb=mean_coef(sb)
            C+=np.einsum('nm,ni,nmj->ij',f*cb,X,Ab)
    return C/Z

def Gtorus(beta,dim,L,R,Kmax=6000):
    # walk sum on the torus: sum_xi G(x-y+xi) = sum_{k>=1} beta^k * #walks on torus; exact by matrix power / FFT
    shape=(L,)*dim; f=np.zeros(shape); f[(0,)*dim]=1.0; tot=0.0; idx=R
    for k in range(1,Kmax+1):
        g=np.zeros(shape)
        for a in range(dim): g+=np.roll(f,1,axis=a)+np.roll(f,-1,axis=a)
        f=g*beta; tot+=f[idx]
        if f.sum()<1e-16: break
    return tot

print("== S1: 2 sites double bond, d=2, L=2")
Xlo,Wlo=grid_s3(14,14,20); Xhi,Whi=grid_s3(30,30,48)
worst={}
for betaW in (0.05,0.1,0.2,0.3,0.4,0.6,0.8,1.0,1.4,1.8):
    beta=betaW/4; J=betaW
    bound=np.sqrt(2)*Gtorus(beta,1,2,(1,))
    best=-1;bG=None
    for trial in range(400):
        G1,G2=rG(),rG()
        C=E_S1(J,G1,G2,Xlo,Wlo); n=opnorm(C)
        if n>best: best,bG=n,(G1,G2)
    triv=opnorm(E_S1(J,np.eye(4),np.eye(4),Xhi,Whi))
    hi=opnorm(E_S1(J,*bG,Xhi,Whi))
    m=max(triv,hi)
    print(f" beta_W={betaW:<4} exact trivial norm={triv:.6f} (closed form I2/I1(2J)={sp.ive(2,2*J)/sp.ive(1,2*J):.6f}) adversarial={hi:.6f}  bound sqrt2 SumG={bound:.6f} ratio={m/bound:.4f} bites={bound<1}")
    worst[('S1',betaW)]=m/bound
print("== S2: 3-site ring, d=2, L=3, frustrated holonomies and both signs of beta")
Xlo2,Wlo2=grid_s3(9,9,12); Xhi2,Whi2=grid_s3(14,14,18)
for betaW in (0.1,0.3,0.6,1.0,1.5):
    beta=betaW/4; bound=np.sqrt(2)*Gtorus(beta,1,3,(1,))
    for sgn in (1,-1):
        J=sgn*betaW; best=-1;bG=None
        for trial in range(25):
            Gs=(rG(),rG(),rG())
            n=opnorm(E_S2(J,*Gs,Xlo2,Wlo2))
            if n>best: best,bG=n,Gs
        triv=opnorm(E_S2(J,np.eye(4),np.eye(4),np.eye(4),Xhi2,Whi2))
        hi=opnorm(E_S2(J,*bG,Xhi2,Whi2))
        m=max(triv,hi)
        print(f" beta_W={betaW:<4} sign={sgn:+d} trivial={triv:.6f} adversarial={hi:.6f} bound={bound:.6f} ratio={m/bound:.4f} bites={bound<1}")
        worst[('S2',betaW,sgn)]=m/bound
print("== S3: 4-site 2x2 torus, d=3, L=2, near threshold and below, pair=diag and neighbour")
Xlo3,Wlo3=grid_s3(8,8,10); Xhi3,Whi3=grid_s3(12,12,16)
for betaW in (0.1,0.25,0.5,0.8,0.98):
    beta=betaW/4
    bd=np.sqrt(2)*Gtorus(beta,2,2,(1,1)); bn=np.sqrt(2)*Gtorus(beta,2,2,(1,0))
    for pair,bound in (('diag',bd),('nbr',bn)):
        best=-1;bG=None
        for trial in range(14):
            Gs=[rG() for _ in range(8)]
            n=opnorm(E_S3(betaW,Gs,Xlo3,Wlo3,pair))
            if n>best: best,bG=n,Gs
        triv=opnorm(E_S3(betaW,[np.eye(4)]*8,Xhi3,Whi3,pair))
        hi=opnorm(E_S3(betaW,bG,Xhi3,Whi3,pair))
        m=max(triv,hi)
        print(f" beta_W={betaW:<5} pair={pair:<5} trivial={triv:.6f} adversarial={hi:.6f} bound={bound:.6f} ratio={m/bound:.4f} bites={bound<1}")
        worst[('S3',betaW,pair)]=m/bound
mx=max(worst.values())
print("\nmax ratio norm/bound over all cells:",round(mx,4),"at",max(worst,key=worst.get))
print("VERDICT exact slab two-point operator norm <= sqrt2 Sum G on every cell:", "PASS" if mx<=1+1e-6 else "FAIL")
print("Coverage caveat: the small torus bound is nontrivial only where 'bites=True'.")
