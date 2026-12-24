#!/usr/bin/env python3
"""Every number printed in the area-law note. Two independent routes per quantity; verdicts from residuals.
Writes table_tension.tex and table_windows.tex next to the note."""
import os, sys
from fractions import Fraction as Fr
import mpmath as mp, numpy as np, sympy as sp
mp.mp.dps=40; FAIL=[]
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"..")
def verdict(n,ok,d=""):
    print(("PASS  " if ok else "FAIL  ")+n+("  "+d if d else ""))
    if not ok: FAIL.append(n)
c1=lambda x: mp.besseli(2,x)/mp.besseli(1,x)
# ---- windows, exact
def wH(d): return Fr(1,2*(d-1))
def wCNS(d): return Fr(1,8*(d-1))
def wE(d): return Fr(1,6*(d-1))
for d in (2,3,4,5):
    print(f"d={d}: H {wH(d)} beta_W={4*wH(d)}; CNS {wCNS(d)} beta_W={4*wCNS(d)}; E {wE(d)} beta_W={4*wE(d)}; R at threshold={8*(d-1)*wH(d)}")
verdict("H/CNS = 4 for every d",all(wH(d)/wCNS(d)==4 for d in range(2,100)))
verdict("H/E = 3 for every d",all(wH(d)/wE(d)==3 for d in range(2,100)))
verdict("field radius at threshold = 4 < rho*",all(8*(d-1)*wH(d)==4 for d in range(2,100)))
x=sp.symbols('x'); P=30720-128*x-256*x**2-6*x**3
xs=[r for r in sp.Poly(P,x).nroots(n=30) if abs(sp.im(r))<1e-20 and sp.re(r)>0][0]; rho=2*mp.sqrt(mp.mpf(str(sp.re(xs))))
print("rho* =",mp.nstr(rho,10)); verdict("4 < rho*",rho>4)
# ---- m_G two ways
def mG_closed(b,d): return mp.acosh(1/(2*b)-(d-2))
def mG_root(b,d):
    lo,hi=mp.mpf(0),mp.mpf(60); f=lambda a: b*(2*mp.cosh(a)+2*(d-2))-1
    for _ in range(200):
        mid=(lo+hi)/2
        if f(mid)<0: lo=mid
        else: hi=mid
    return (lo+hi)/2
rows=[]; ok=True
for d in (3,4):
    for bW in [mp.mpf(s) for s in ('0.1','0.1666666667','0.2222222222','0.3333333333','0.345','0.5','0.6','0.66')]:
        b=bW/4
        if 2*(d-1)*b>=1: continue
        a=mG_closed(b,d); e=mG_root(b,d); ok&=abs(a-e)<mp.mpf(10)**-25
        rows.append((d,bW,a,-mp.log(c1(bW))))
verdict("m_G closed form equals the root of q(a)=1",ok)
tb=["\\begin{tabular}{rrrrr}","\\hline","$d$ & $\\beta_W$ & $\\beta$ & $m(\\beta)$ & $-\\log(I_2/I_1)(\\beta_W)$\\\\","\\hline"]
for (d,bW,a,s) in rows:
    tb.append(f"{d} & {mp.nstr(bW,4)} & {mp.nstr(bW/4,4)} & {mp.nstr(a,4)} & {mp.nstr(s,4)}\\\\")
tb+=["\\hline","\\end{tabular}"]; open(os.path.join(OUT,"table_tension.tex"),"w").write("\n".join(tb)+"\n")
verdict("m(beta) is below the leading strong-coupling tension on every row",all(a<s for (_,_,a,s) in rows))
# ---- Green function: walk sum, Fourier integral, tilt bound
def G_walk(b,dim,R,K=2000,L=None):
    L=L or 4*R+60; shape=(L,)*dim; f=np.zeros(shape); f[(0,)*dim]=1.0; tot=0.0; fac=float(b)
    idx=(R%L,)+(0,)*(dim-1)
    w=1.0
    for k in range(1,K+1):
        g=sum(np.roll(f,1,axis=a)+np.roll(f,-1,axis=a) for a in range(dim))*fac; f=g
        tot+=f[idx]
        if f.sum()<1e-18: break
    return tot
def G_fourier(b,dim,R):
    if dim==1:
        m=mp.acosh(1/(2*b)); return mp.e**(-m*R)/(2*b*mp.sinh(m))
    N=2048 if dim==2 else 256
    k=2*np.pi*np.arange(N)/N
    if dim==2:
        c1_,c2_=np.meshgrid(np.cos(k),np.cos(k),indexing='ij'); den=1-2*float(b)*(c1_+c2_)
        ph=np.cos(k[:,None]*R); val=(ph/den).mean()
    else:
        c=np.cos(k); den=1-2*float(b)*(c[:,None,None]+c[None,:,None]+c[None,None,:]); ph=np.cos(k[:,None,None]*R); val=(ph/den).mean()
    return val
def G_tilt(b,d,R):
    m=mG_closed(b,d); best=mp.inf
    for j in range(1,400):
        a=m*j/400; q=b*(2*mp.cosh(a)+2*(d-2))
        if q<1: best=min(best,mp.e**(-a*R)*q/(1-q))
    return best
ok=True
for d,bW,Rs in ((2,1.2,(1,3,6)),(3,0.8,(1,3,6)),(4,0.5,(1,3,6))):
    b=mp.mpf(bW)/4
    for R in Rs:
        w=G_walk(b,d-1,R); fo=float(G_fourier(b,d-1,R)); ti=float(G_tilt(b,d,R))
        print(f"   d={d} beta_W={bW} R={R}: G walk={w:.8f} fourier={fo:.8f} tilt bound={ti:.6f}  sqrt2 G={2**.5*w:.5f}")
        ok&=abs(w-fo)<2e-5*max(1,abs(w))+1e-6 and w<=ti*(1+1e-9)
verdict("G by walk sum equals G by Fourier integral, and both sit below the tilt bound",ok)
# ---- d=2 exact, all sides
viol=0;n=0
for k in range(1,100):
    b=mp.mpf(k)/200; m=mG_closed(b,2)
    for R in range(1,41):
        G=mp.e**(-m*R)/(2*b*mp.sinh(m)); n+=1; viol+= c1(4*b)**R>G*(1+mp.mpf(10)**-25)
verdict("d=2: exact c1(4 beta)^R <= G(R)",viol==0,f"cells={n}")
print("   d=2 exact tension vs m(beta):",[(float(b),round(float(-mp.log(c1(4*mp.mpf(b)))),5),round(float(mG_closed(mp.mpf(b),2)),5)) for b in (0.01,0.1,0.25,0.4)])
# ---- the single-link facts used
b=lambda r:r/(2+mp.sqrt(4+r*r))
grid=[mp.mpf(j)/50 for j in range(1,200)]
verdict("Riccati: c1 > b on (0,4]",all(c1(r)>b(r) for r in grid))
verdict("kappa_perp < 1/4 on (0,4] and decreasing",all(c1(r)/r<mp.mpf(1)/4 for r in grid) and all(c1(grid[i])/grid[i]>c1(grid[i+1])/grid[i+1] for i in range(len(grid)-1)))
k=sp.symbols('k',positive=True); xx=k**2
c2=(32+10*xx)/(80+xx); c3=2+12*xx/(120+xx)-(xx/4)/c2
verdict("(E3) identity (sympy)",sp.simplify(c3-xx/8-(30720-128*xx-256*xx**2-6*xx**3)/(8*(xx+120)*(5*xx+16)))==0)
# ---- windows table, exact, including the Durhuus-Frohlich preprint constants read as beta_DF = beta_W
Kc2=mp.log(1+mp.sqrt(2))/2; Kc3=mp.mpf('0.221654626'); dual3=-mp.log(mp.tanh(Kc3))/2
print("Z2 comparators: Kc(Z^2)=",mp.nstr(Kc2,6)," Kc(Z^3)=",mp.nstr(Kc3,6)," dual of Kc(Z^3)=",mp.nstr(dual3,6))
verdict("Theorem 1 over the Z2 routes: 1/0.7614 = 1.31 in d=3, (2/3)/0.2217 = 3.01 in d=4",abs(1/dual3-mp.mpf('1.313'))<1e-3 and abs((mp.mpf(2)/3)/Kc3-mp.mpf('3.008'))<1e-3)
verdict("Theorem 1 passes the Z2 deconfinement points 0.7614 (d=3), 0.4407 (d=4)",1>dual3 and mp.mpf(2)/3>Kc2)
verdict("CNS at N=2 equals the DF proved range",all(4*wCNS(d)==Fr(1,2*(d-1)) for d in range(2,100)))
verdict("Theorem 1 is twice the DF parenthetical and four times the DF proved range in beta_W",all(4*wH(d)==2*Fr(1,d-1) and 4*wH(d)==4*Fr(1,2*(d-1)) for d in range(2,100)))
def f(x): return f"${x}$"
rowsW=[("Durhuus-Fr\\\"ohlich [DF80, pp.~133, 147], with proof",f(Fr(1,4)),f(Fr(1,6))),
("Durhuus-Fr\\\"ohlich [DF80, p.~147], in parentheses, no proof; see Remark 1",f(Fr(1,2)),f(Fr(1,3))),
("Cao-Nissim-Sheffield [CNS25b, Theorem 1.6, $N=2$]",f(4*wCNS(3)),f(4*wCNS(4))),
("$\\mathbb Z_2$ comparison (Remark 2), Ising slab [ABF87]",f"${mp.nstr(Kc2,4)}$",f"${mp.nstr(Kc3,4)}$"),
("The same with $d=3$ duality, free boundary [LP81, Aiz25]",f"${mp.nstr(dual3,4)}$","--"),
("Theorem 1",f(4*wH(3)),f(4*wH(4))),
("Theorem 2 (every $N$, machine-checked)",f(Fr(1,4*2)),f(Fr(1,4*3)))]
tw=["\\begin{tabular}{lrr}","\\hline","Source & $d=3$ & $d=4$\\\\","\\hline"]
for r_ in rowsW: tw.append(f"{r_[0]} & {r_[1]} & {r_[2]}\\\\")
tw+=["\\hline","\\end{tabular}"]; open(os.path.join(OUT,"table_windows.tex"),"w").write("\n".join(tw).replace("--","n/a")+"\n")
# ---- infrared ceiling for any slab bound uniform in the gauge field, d=4: O(4) on Z^3
I3a=mp.quad(lambda t: mp.e**(-3*t)*mp.besseli(0,t)**3,[0,1,10,100,mp.inf])
k=(np.arange(160)+0.5)*2*np.pi/160; c=np.cos(k); den=3-(c[:,None,None]+c[None,:,None]+c[None,None,:]); I3b=(1/den).mean()
print("Watson integral I3=∫1/(3-Σcos): Bessel route",mp.nstr(I3a,10)," midpoint grid",round(float(I3b),6))
verdict("Watson integral by two routes",abs(float(I3a)-I3b)<3e-3 and abs(I3a-mp.mpf('0.5054620197'))<1e-8)
Jfss=2*I3a; print("FSS ceiling J = (N/2) I3 at N=4:",mp.nstr(Jfss,6),"  Theorem 1 / ceiling:",mp.nstr((mp.mpf(2)/3)/Jfss,4),"  ceiling / Theorem 1:",mp.nstr(Jfss/(mp.mpf(2)/3),4))
verdict("FSS sanity: N=1 and N=3 ceilings sit above the known K_c 0.2217 and J_c 0.693",I3a/2>Kc3 and 3*I3a/2>0.693)
verdict("d=4: Theorem 1 is below the ceiling 1.0109 by the factor 1.516",abs(Jfss-mp.mpf('1.01092'))<1e-4 and abs(Jfss/(mp.mpf(2)/3)-mp.mpf('1.5164'))<1e-3)
# ---- Theorem 2 against the exact d=2 loop, and its exact and closed windows
viol=0;cells=0
for k in range(1,40):
    J=mp.mpf(k)/100; p=1-mp.e**(-2*J)
    if 2*p>=1: continue
    for R in range(1,9):
        for T in range(1,9):
            cells+=1; viol+= c1(J)**(R*T) > ((2*p)**R/(1-2*p))**T
verdict("Theorem 2 bound above the exact d=2 SU(2) loop (I2/I1(J))^(RT)",viol==0,f"cells={cells}")
print("   Theorem 2 windows from 2np<1: d=3",mp.nstr(-mp.log(1-mp.mpf(1)/4)/2,5)," d=4",mp.nstr(-mp.log(1-mp.mpf(1)/6)/2,5),"; closed 1/(4n): 1/8, 1/12")
# ---- quaternion normalisation, DF display (5.1): unnormalised trace is 2 s.t
rng=np.random.default_rng(7)
def phi(s):
    a,b,c,e=s; return np.array([[a+1j*e,-b+1j*c],[b+1j*c,a-1j*e]])
r=[]
for _ in range(500):
    u=rng.normal(size=4); u/=np.linalg.norm(u); v=rng.normal(size=4); v/=np.linalg.norm(v)
    r.append(np.trace(np.linalg.inv(phi(u))@phi(v)).real/np.dot(u,v))
verdict("Tr(phi(s)^-1 phi(t)) = 2 s.t, so DF's display s.t = tr(...) needs the normalised trace",max(abs(np.array(r)-2))<1e-6)
# ---- Jacobi check of the appendix: sigma_1 = 1 on 0<k<=2, two routes
def T0(k,n=80):
    rr=lambda nu: mp.besseli(nu+1,k)/mp.besseli(nu,k)
    M=mp.zeros(n)
    for m in range(n):
        M[m,m]=m+k*rr(m+1)
        if m+1<n: M[m,m+1]=-k/2; M[m+1,m]=-k/2
    return M
ok=True; worst=mp.inf
for kk in ('0.1','0.5','1','1.5','2'):
    k=mp.mpf(kk); M=T0(k); E=mp.eigsy(M,eigvals_only=True); e=sorted(E,key=lambda x:mp.re(x))
    ok&=abs(e[0])<mp.mpf(10)**-20 and e[1]>=1-mp.mpf(10)**-20; worst=min(worst,e[1])
    print(f"   k={kk}: lowest two eigenvalues of T^(0): {mp.nstr(e[0],4)}, {mp.nstr(e[1],10)}")
verdict("T^(0) has eigenvalue 0 and every other eigenvalue >= 1 for k in (0,2]",ok,f"min second eigenvalue {mp.nstr(worst,10)}")
# ---- the short pivot chain, exact rationals on a grid of k^2 in (0,4]; bounds as printed in the appendix
ok=True
for j in range(1,401):
    xx_=Fr(j,100)
    c2_=(32+10*xx_)/(80+xx_); bound=(xx_/4)/c2_
    ok&= bound<=Fr(7,6) and 2-bound>=Fr(5,6)
verdict("appendix: (k^2/4)/c_2(k) <= 7/6 on 0<k<=2 (exact rationals, grid), p_3 >= 5/6",ok)
ok=True
for kk in [mp.mpf(j)/50 for j in range(1,101)]:
    rr=lambda nu: mp.besseli(nu+1,kk)/mp.besseli(nu,kk)
    a=lambda m: m-1+kk*rr(m+1); b2=kk**2/4
    det=a(0)*a(1)-b2; p=a(2)-b2*a(0)/det; ok&=det<0 and p>=(32+10*kk**2)/(80+kk**2)-mp.mpf(10)**-25
    for m in range(3,30):
        p=a(m)-b2/p; lb=mp.mpf(5)/6 if m==3 else (mp.mpf(9)/5 if m==4 else 1); ok&= p>=lb-mp.mpf(10)**-25
verdict("appendix: true pivots satisfy det B<0, p_2>=c_2, p_3>=5/6, p_4>=9/5, p_m>=1 (k grid, Bessel values)",ok)
# ---- kappa_perp and leading asymptotics used in the text
verdict("m(beta)/(-log beta) tends to 1",all(abs(mG_closed(mp.mpf(10)**-e,4)/(-mp.log(mp.mpf(10)**-e))-1)<mp.mpf(3)/e for e in (6,12,24)))
print("\nOVERALL:", "ALL PASS" if not FAIL else "FAILURES: "+"; ".join(FAIL)); sys.exit(1 if FAIL else 0)
