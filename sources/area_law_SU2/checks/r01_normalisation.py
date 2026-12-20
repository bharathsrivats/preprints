#!/usr/bin/env python3
"""Referee item 1 and 8. Independent normalisation checks. Verdicts computed from residuals.
(a) Re Tr(U B' V^* B^*) = 2 <u, B v B'^*>, Gamma in SO(4), Gamma_yx = Gamma_xy^T.
(b) CNS weight N beta Re Tr with N=2 equals weight exp(4 beta <u,Gamma v>) so O(4) coupling per bond J = 4 beta = beta_W.
(c) Wilson beta_W(1 - Re Tr/N) gives beta_W = N^2 beta.
(d) O(4) critical mean-field J_MF = n/z, n=4, z=2(d-1): equals 2/(d-1).
(e) DF preprint page 49 identity tested under ordered and unordered bond sums, normalised and unnormalised trace.
"""
import numpy as np
rng=np.random.default_rng(101)
sig=[np.eye(2,dtype=complex),1j*np.array([[0,1],[1,0]],dtype=complex),1j*np.array([[0,-1j],[1j,0]],dtype=complex),1j*np.array([[1,0],[0,-1]],dtype=complex)]
def q2m(u): return sum(u[i]*sig[i] for i in range(4))
def m2q(M): return np.array([np.trace(M@sig[i].conj().T).real/2 for i in range(4)])
def rnd():
    x=rng.normal(size=4); return x/np.linalg.norm(x)
res=[];orth=[];det=[];sym=[]
for _ in range(2000):
    u,v,b,bp=rnd(),rnd(),rnd(),rnd()
    U,V,B,Bp=map(q2m,(u,v,b,bp))
    lhs=np.trace(U@Bp@V.conj().T@B.conj().T).real
    Gv=m2q(B@V@Bp.conj().T)
    res.append(abs(lhs-2*u@Gv))
    Gam=np.array([m2q(B@sig[j]@Bp.conj().T) for j in range(4)]).T
    orth.append(np.abs(Gam.T@Gam-np.eye(4)).max()); det.append(abs(np.linalg.det(Gam)-1))
    Gam2=np.array([m2q(B.conj().T@sig[j]@Bp) for j in range(4)]).T
    sym.append(np.abs(Gam2-Gam.T).max())
print(f"max |ReTr-2<u,Gamma v>|={max(res):.2e}  orth={max(orth):.2e}  det-1={max(det):.2e}  Gamma_yx-Gamma_xy^T={max(sym):.2e}")
print("VERDICT (a):", "PASS" if max(res+orth+det+sym)<1e-12 else "FAIL")
# (b),(c): coupling by finite difference of the action. S=N beta Re Tr with N=2
beta=0.137; N=2; dJ=[]
for _ in range(500):
    u,v=rnd(),rnd(); S=N*beta*np.trace(q2m(u)@q2m(v).conj().T).real
    dJ.append(abs(S-4*beta*(u@v)))
print("CNS weight minus 4 beta <u,v>:",max(dJ),"VERDICT (b):","PASS" if max(dJ)<1e-12 else "FAIL")
betaW=N**2*beta
print("Wilson weight (beta_W/N)ReTr minus CNS weight:",abs(betaW/N-N*beta),"VERDICT (c):","PASS" if abs(betaW/N-N*beta)<1e-14 else "FAIL")
for d in (2,3,4,5,6):
    z=2*(d-1); print(f"d={d}: O(4) mean-field J=n/z={4/z:.6f}, theorem threshold 2/(d-1)={2/(d-1):.6f}")
# (e) DF page 49: sum_{ij} tr(g_i^-1 b g_j t^-1) = sum <S_i,O S_j> = -(S,Delta S)+2(nu-1)|Lambda|. Use a periodic L^(nu-1) box with L>=3.
def test(nu,L,seed=3):
    r=np.random.default_rng(seed); dim=nu-1; sites=np.arange(L**dim); shape=(L,)*dim
    idx=lambda c: int(np.ravel_multi_index(c,shape))
    S=r.normal(size=(L**dim,4)); S/=np.linalg.norm(S,axis=1,keepdims=True)
    bonds=[]
    for s in sites:
        c=np.array(np.unravel_index(s,shape))
        for a in range(dim):
            e=c.copy(); e[a]=(e[a]+1)%L; O=np.linalg.qr(r.normal(size=(4,4)))[0]; bonds.append((s,idx(e),O))
    # (S,Delta S) with Delta from (5.3): (Delta X)_i = sum_j (X_i - O_ij X_j), O_ji=O_ij^T
    DS=np.zeros_like(S)
    for i,j,O in bonds:
        DS[i]+=S[i]-O@S[j]; DS[j]+=S[j]-O.T@S[i]
    quad=(S*DS).sum()
    unordered=sum(S[i]@(O@S[j]) for i,j,O in bonds)
    ordered=2*unordered
    rhs=-quad+2*(nu-1)*L**dim
    sq=sum(((S[i]-O@S[j])**2).sum() for i,j,O in bonds)
    print(f" nu={nu} L={L}: (S,DeltaS)={quad:.6f}  sum_bonds|S_i-OS_j|^2={sq:.6f}  RHS=-(S,DS)+2(nu-1)|L|={rhs:.6f}  sum_unordered<S,OS>={unordered:.6f}  sum_ordered<S,OS>={ordered:.6f}")
    return quad,sq,rhs,unordered,ordered
ok=True
for nu,L in ((2,4),(3,4),(4,3)):
    q,sq,rhs,un,ord_=test(nu,L)
    ok&=abs(q-sq)<1e-10 and abs(rhs-ord_)<1e-10 and abs(rhs-un)>1e-3
print("VERDICT (e) RHS of DF p.49 equals the ORDERED sum (or twice the unordered one, i.e. the UNNORMALISED trace on unordered bonds), and page 78's bound uses unordered bonds:", "CONFIRMED" if ok else "REFUTED")
