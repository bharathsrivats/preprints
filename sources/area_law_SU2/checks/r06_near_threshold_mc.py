#!/usr/bin/env python3
"""Referee item 7. The small tori of r04 cannot bite near threshold because sqrt2 SumG>1 there. This is the near-threshold test that can fail:
checkerboard heat bath on the slab torus with L large enough that sqrt2 SumG(R)<1 at reachable R, compared with the true operator norm of Phi
(4x4 complex, not the real tensor's spectral norm). Environments: trivial, Haar, frustrated (pi-flux sign pattern). Monte Carlo, labelled as such; reported noise floor
from the largest-R cells. Verdicts from data, one-sided: FAIL only if norm exceeds bound by more than 3 noise floors."""
import numpy as np, sys, time
rng=np.random.default_rng(606)
sig=[np.eye(2,dtype=complex),1j*np.array([[0,1],[1,0]],dtype=complex),1j*np.array([[0,-1j],[1j,0]],dtype=complex),1j*np.array([[1,0],[0,-1]],dtype=complex)]
bas=[s/np.sqrt(2) for s in sig]
SUP=np.zeros((4,4,4,4),dtype=complex)
for i in range(4):
    for j in range(4):
        for a in range(4):
            Y=sig[i]@bas[a]@sig[j].conj().T
            for b in range(4): SUP[i,j,b,a]=np.trace(bas[b].conj().T@Y)
opnorm=lambda C: np.linalg.norm(np.einsum('ij,ijba->ba',C,SUP),2)
def qmul(a,b):
    a0,a1,a2,a3=np.moveaxis(a,-1,0); b0,b1,b2,b3=np.moveaxis(b,-1,0)
    return np.stack([a0*b0-a1*b1-a2*b2-a3*b3,a0*b1+a1*b0+a2*b3-a3*b2,a0*b2-a1*b3+a2*b0+a3*b1,a0*b3+a1*b2-a2*b1+a3*b0],-1)
conj=lambda a:a*np.array([1,-1,-1,-1.])
def rand_su2(sh):
    x=rng.normal(size=tuple(sh)+(4,)); return x/np.linalg.norm(x,axis=-1,keepdims=True)
def vmf(A):
    rho=np.linalg.norm(A,axis=-1); sh=rho.shape; t=np.empty(sh); todo=np.ones(sh,bool)
    while todo.any():
        k=todo.sum(); r=rho[todo]; U=rng.random(k); safe=np.maximum(r,1e-12)
        s=np.where(r>1e-9,1+np.log(U+(1-U)*np.exp(-2*safe))/safe,-1+2*U)
        acc=rng.random(k)<np.sqrt(np.maximum(1-s*s,0)); idx=np.flatnonzero(todo); t[idx[acc]]=s[acc]; todo[idx[acc]]=False
    n=np.where(rho[...,None]>1e-12,A/np.maximum(rho[...,None],1e-12),np.array([1.,0,0,0]))
    w=rng.normal(size=sh+(4,)); w-=(w*n).sum(-1,keepdims=True)*n; w/=np.linalg.norm(w,axis=-1,keepdims=True)
    return t[...,None]*n+np.sqrt(np.maximum(1-t*t,0))[...,None]*w
def Gt(beta,dim,L,R):
    k=2*np.pi*np.arange(L)/L
    grids=np.meshgrid(*[k]*dim,indexing='ij'); den=1-2*beta*sum(np.cos(g) for g in grids)
    return (np.cos(grids[0]*R)/den).mean()   # R!=0, x along e1
def run(dim,L,J,env,sweeps,burn):
    sh=(L,)*dim; U=rand_su2(sh)
    if env=='trivial':
        Vl=np.zeros((dim,)+sh+(4,)); Vl[...,0]=1; Vr=Vl.copy()
    elif env=='haar':
        Vl=rand_su2((dim,)+sh); Vr=rand_su2((dim,)+sh)
    else:
        Vl=np.zeros((dim,)+sh+(4,)); Vr=Vl.copy(); Vr[...,0]=1; idx=np.indices(sh)
        for mu in range(dim):
            s=np.ones(sh)
            for nu in range(mu): s=s*(-1.0)**idx[nu]
            Vl[mu,...,0]=s
    par=np.indices(sh).sum(0)%2; masks=[par==0,par==1]
    Rs=list(range(1,L//2+1)); C=np.zeros((len(Rs),4,4)); cnt=0
    for sw in range(sweeps):
        for m in masks:
            A=np.zeros(sh+(4,))
            for mu in range(dim):
                A+=qmul(qmul(Vr[mu],np.roll(U,-1,axis=mu)),conj(Vl[mu]))
                A+=qmul(qmul(conj(np.roll(Vr[mu],1,axis=mu)),np.roll(U,1,axis=mu)),np.roll(Vl[mu],1,axis=mu))
            A*=J; U[m]=vmf(A[m])
        if sw>=burn:
            for i,R in enumerate(Rs):
                V=np.roll(U,-R,axis=0)
                if env=='trivial':
                    C[i]+=(U[...,:,None]*V[...,None,:]).mean(axis=tuple(range(dim)))
                else:
                    C[i]+=U[(0,)*dim][:,None]*V[(0,)*dim][None,:]
            cnt+=1
    return Rs,C/cnt
FAIL=[];nbite=0;tot=0
t0=time.time()
for (d,L,J,sw) in ((3,32,0.90,3000),(3,32,0.98,3000),(4,14,0.60,2500),(4,14,0.66,2500)):
    beta=J/4; dim=d-1
    for env in ('trivial','haar','frust'):
        Rs,C=run(dim,L,J,env,sw if env=='trivial' else sw*3,300)
        noise=opnorm(C[-1])
        row=[]
        for i,R in enumerate(Rs):
            b=2**.5*Gt(beta,dim,L,R); n=opnorm(C[i]); tot+=1
            bite=b<1; nbite+=bite
            if bite: row.append(f"R={R}:{n:.3f}/{b:.3f}")
            if n>b+3*noise: FAIL.append((d,J,env,R,n,b))
        print(f"d={d} L={L} J=beta_W={J} env={env:<8} noise~{noise:.3f}  norm/bound where bound<1: {' '.join(row)}  [{time.time()-t0:.0f}s]",flush=True)
print(f"cells={tot} with bound<1={nbite}")
print("VERDICT near-threshold norm of Phi <= sqrt2 SumG + 3 noise:", "PASS" if not FAIL else f"FAIL {FAIL}")
