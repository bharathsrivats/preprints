#!/usr/bin/env python3
"""Where must the slab method stop? (1) d=4, N_t=1 SU(2): Polyakov order must not appear below beta_W=2/3.
(2) 3D O(4) ferromagnet (trivial environment, the worst case the uniform bound must cover): order must not appear below J=2/3.
(3) Tight d=2 inequality c1(4 beta)^R <= G(R).
Verdicts come from the measurements."""
import numpy as np, mpmath as mp, math, sys, time
mp.mp.dps=25; rng=np.random.default_rng(777); FAIL=[]
def verdict(n,ok,d=""):
    print(("PASS  " if ok else "FAIL  ")+n+("  "+d if d else "")); 
    if not ok: FAIL.append(n)
def qmul(a,b):
    a0,a1,a2,a3=np.moveaxis(a,-1,0); b0,b1,b2,b3=np.moveaxis(b,-1,0)
    return np.stack([a0*b0-a1*b1-a2*b2-a3*b3,a0*b1+a1*b0+a2*b3-a3*b2,a0*b2-a1*b3+a2*b0+a3*b1,a0*b3+a1*b2-a2*b1+a3*b0],-1)
conj=lambda a:a*np.array([1,-1,-1,-1.])
def rand_su2(sh):
    x=rng.normal(size=tuple(sh)+(4,)); return x/np.linalg.norm(x,axis=-1,keepdims=True)
def sample_vmf(A):
    rho=np.linalg.norm(A,axis=-1); sh=rho.shape; t=np.empty(sh); todo=np.ones(sh,bool)
    while todo.any():
        k=todo.sum(); r=rho[todo]; U=rng.random(k); safe=np.maximum(r,1e-12)
        s=np.where(r>1e-9,1+np.log(U+(1-U)*np.exp(-2*safe))/safe,-1+2*U)
        acc=rng.random(k)<np.sqrt(np.maximum(1-s*s,0)); idx=np.flatnonzero(todo); t[idx[acc]]=s[acc]; todo[idx[acc]]=False
    n=np.where(rho[...,None]>1e-12,A/np.maximum(rho[...,None],1e-12),np.array([1.,0,0,0]))
    w=rng.normal(size=sh+(4,)); w-=(w*n).sum(-1,keepdims=True)*n; w/=np.linalg.norm(w,axis=-1,keepdims=True)
    return t[...,None]*n+np.sqrt(np.maximum(1-t*t,0))[...,None]*w
# ---------------------------------------------------------------- (3)
c1=lambda x: mp.besseli(2,x)/mp.besseli(1,x)
viol=0;n=0
for b in [mp.mpf(k)/200 for k in range(1,100)]:
    m=mp.acosh(1/(2*b)); 
    for R in range(1,41):
        G=mp.e**(-m*R)/(2*b*mp.sinh(m)); n+=1
        if c1(4*b)**R>G*(1+mp.mpf(10)**-20): viol+=1
verdict("d=2 tight: c1(4beta)^R <= G(R), the exact influence is below the Green bound",viol==0,f"cells={n} violations={viol}")
# ---------------------------------------------------------------- (2) 3D O(4), checkerboard heat bath, Binder
def o4_scan(L,J,sweeps=1500,burn=300):
    sh=(L,L,L); s=rand_su2(sh); par=np.indices(sh).sum(0)%2; M2=[];M4=[]
    for sw in range(sweeps):
        for p in (0,1):
            A=J*sum(np.roll(s,1,axis=a)+np.roll(s,-1,axis=a) for a in range(3)); mask=par==p; s[mask]=sample_vmf(A[mask])
        if sw>=burn:
            m=s.mean((0,1,2)); q=(m*m).sum(); M2.append(q); M4.append(q*q)
    m2=np.mean(M2); return L**3*m2, 1-np.mean(M4)/(3*m2*m2) if False else 2-np.mean(M4)/(m2*m2)*0.5
print("== 3D O(4) ferromagnet: susceptibility chi = V<m^2> at L=8,12 (J = beta_W)")
rows={}
for J in (0.60,0.66,0.80,0.90,0.94,0.98,1.10):
    a=o4_scan(8,J)[0]; b=o4_scan(12,J)[0]; rows[J]=(a,b); print(f"   J={J:.2f}  chi(8)={a:8.2f}  chi(12)={b:8.2f}  ratio={b/a:.2f}   (ordered phase grows like (12/8)^3=3.38)")
verdict("O(4) 3D: no order at J=0.66 < 2/3 (chi stays L-independent, ratio < 1.3)",rows[0.66][1]/rows[0.66][0]<1.3,f"ratio={rows[0.66][1]/rows[0.66][0]:.2f}")
verdict("O(4) 3D: ordered by J=1.10 (ratio > 2.5), so the slab method's uniform bound must stop below it",rows[1.10][1]/rows[1.10][0]>2.5,f"ratio={rows[1.10][1]/rows[1.10][0]:.2f}")
# ---------------------------------------------------------------- (1) N_t=1 SU(2) in d=4: heat bath for U, Metropolis for spatial V
def nt1(L,bW,sweeps=1200,burn=300,step=0.5):
    beta=bW/4; sh=(L,L,L); U=rand_su2(sh); V=rand_su2((3,)+sh); par=np.indices(sh).sum(0)%2; P=[];acc=[]
    def staple_spatial(V,mu):
        S=np.zeros(sh+(4,))
        for nu in range(3):
            if nu==mu: continue
            Vmu=V[mu]; Vnu=V[nu]
            # up staple: V_nu(x+mu) V_mu(x+nu)^* V_nu(x)^*
            a=qmul(qmul(np.roll(Vnu,-1,axis=mu),conj(np.roll(Vmu,-1,axis=nu))),conj(Vnu))
            # down staple: V_nu(x+mu-nu)^* V_mu(x-nu)^* V_nu(x-nu)
            b=qmul(qmul(conj(np.roll(np.roll(Vnu,-1,axis=mu),1,axis=nu)),conj(np.roll(Vmu,1,axis=nu))),np.roll(Vnu,1,axis=nu))
            S+=a+b
        return S
    for sw in range(sweeps):
        # temporal links: exp(4 beta <U_x, V U_y V^*>), L_t=1 so top and bottom environments coincide
        for p in (0,1):
            A=np.zeros(sh+(4,))
            for mu in range(3):
                Vm=V[mu]; A+=qmul(qmul(Vm,np.roll(U,-1,axis=mu)),conj(Vm))
                Vb=np.roll(V[mu],1,axis=mu); A+=qmul(qmul(conj(Vb),np.roll(U,1,axis=mu)),Vb)
            A*=4*beta; mask=par==p; U[mask]=sample_vmf(A[mask])
        # spatial links: Metropolis with action 2beta[Re Tr(V S^*)-type + sum_{+-} Re Tr(U_x V U_y^* V^*)]; even-odd by the link's base site in each direction
        for mu in range(3):
            coord=np.indices(sh)
            # sublattices so that updated links share no plaquette
            sub=(coord.sum(0)%2)
            for q in (0,1):
                prop=rand_su2(sh)*step; prop[...,0]+=np.sign(rng.choice([-1,1],size=sh))*0+1.0; prop/=np.linalg.norm(prop,axis=-1,keepdims=True)
                new=qmul(prop,V[mu])
                Up=np.roll(U,-1,axis=mu)
                def act(W):
                    # temporal plaquette: Re Tr(U_x W U_y^* W^*) = 2 * real part of quaternion product
                    t=qmul(qmul(qmul(U,W),conj(Up)),conj(W))[...,0]
                    return 2*t
                S=staple_spatial(V,mu)
                dSpat=2*((new*S).sum(-1)-(V[mu]*S).sum(-1))  # Re Tr(W X)=2<W,X^*>; staple written so that Re Tr(W S)=2 <W,conj S>; sign corrected below
                # exact recomputation for staples: Re Tr(W S) = 2*(W*conj(S))[0]... use qmul
                dSpat=2*(qmul(new,S)[...,0]-qmul(V[mu],S)[...,0])
                dS=2*beta*(act(new)-act(V[mu])+dSpat)
                accept=(sub==q)&(rng.random(sh)<np.exp(np.minimum(dS,0)))
                V[mu][accept]=new[accept]; acc.append(accept.sum()/(sub==q).sum())
        if sw>=burn: P.append(U[...,0].mean())
    P=np.array(P); return L**3*np.mean(P*P), np.mean(acc)
print("== d=4, N_t=1: Polyakov susceptibility chi_P = V<(mean tr U)^2> at L=6,10")
t0=time.time(); r2={}
for bW in (0.55,0.65,0.75,0.85,0.95,1.05,1.20):
    a,acc=nt1(6,bW); b,_=nt1(10,bW,sweeps=800,burn=200); r2[bW]=(a,b); print(f"   beta_W={bW:.2f}  chi(6)={a:7.3f}  chi(10)={b:7.3f}  ratio={b/a:.2f}  (ordered: (10/6)^3=4.63)  acc={acc:.2f}")
print(f"   N_t=1 wall {time.time()-t0:.0f}s")
verdict("N_t=1: no Polyakov order at beta_W=0.65 < 2/3 (ratio < 1.5)",r2[0.65][1]/r2[0.65][0]<1.5,f"ratio={r2[0.65][1]/r2[0.65][0]:.2f}")
print(); print("OVERALL:", "ALL PASS" if not FAIL else "FAILURES: "+"; ".join(FAIL))
