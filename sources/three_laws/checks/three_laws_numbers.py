#!/usr/bin/env python3
"""Every number and identity in the revised Three Laws paper. Two independent routes per item; verdicts computed from residuals.
Model: two-level system, gap w>=0 (ground 0, excited w), bath temperature T=1. N steps: quench the gap with the state frozen, then equilibrate fully."""
import os, sys
import mpmath as mp
HERE=os.path.dirname(os.path.abspath(__file__))
mp.mp.dps=60; FAIL=[]
def verdict(n,ok,d=""):
    print(("PASS  " if ok else "FAIL  ")+n+("  "+d if d else "")); 
    if not ok: FAIL.append(n)
gam=lambda V:1/mp.sqrt(1-V**2)
eta=lambda V:mp.atanh(V)
def D_pop(p,q):   # relative entropy of excited populations, p||q
    r=mp.mpf(0)
    if p>0: r+=p*mp.log(p/q)
    if p<1: r+=(1-p)*mp.log((1-p)/(1-q))
    return r
popV=lambda V:(1-V)/2            # excited population at visibility V
D_V=lambda a,b:D_pop(popV(a),popV(b))
# 1. Identity: I(V) = 1/(1-V^2) as Bernoulli Fisher information, and as minus the Hessian of the entropy
S=lambda V:-(popV(V)*mp.log(popV(V))+(1-popV(V))*mp.log(1-popV(V)))
res=max(abs(-mp.diff(S,V,2)-gam(V)**2)/gam(V)**2 for V in map(mp.mpf,("0","0.3","0.7","0.99")))
res2=max(abs(mp.diff(S,V,1)+eta(V))/(1+abs(eta(V))) for V in map(mp.mpf,("0","0.3","0.7","0.99")))
verdict("gamma^2 = -d^2 S/dV^2 and dS/dV = -eta",res<1e-30 and res2<1e-30,mp.nstr(max(res,res2),3))
# 2. Exact form: D(V1||V2) = ln(gamma2/gamma1) - V1 (eta2 - eta1)
res=0
for a,b in [("0","0.5"),("0.2","0.9"),("0.9","0.2"),("0.5","0.999999"),("0.999","0.9999")]:
    a,b=mp.mpf(a),mp.mpf(b)
    res=max(res,abs(D_V(a,b)-(mp.log(gam(b)/gam(a))-a*(eta(b)-eta(a)))))
verdict("relative entropy = ln(gamma2/gamma1) - V1(eta2-eta1)",res<1e-40,mp.nstr(res,3))
# 3. One-step reset: D(0||V) = ln gamma(V), and in epsilon
res=0
for e in map(mp.mpf,("0.25","0.01","1e-6","1e-20")):
    V=1-2*e; res=max(res,abs(D_V(mp.mpf(0),V)-mp.log(gam(V))),abs(mp.log(gam(V))+mp.log(4*e*(1-e))/2))
verdict("one-step: D(0||V) = ln gamma(V) = -(1/2) ln(4 eps (1-eps))",res<1e-40,mp.nstr(res,3))
# 4. Small step: D(V||V+dV) = (1/2) gamma^2 dV^2 + O(dV^3)
ok=True; rows=[]
for V in map(mp.mpf,("0","0.5","0.9","0.99")):
    d=mp.mpf(10)**-6
    r=D_V(V,V+d)/(gam(V)**2*d**2/2); rows.append(mp.nstr(r-1,3)); ok&=abs(r-1)<1e-3
verdict("small step: D = (1/2) gamma^2 dV^2",ok,str(rows))
# 5. First-law accounting against the relative entropy: independent route through work and heat
def protocol(Vs):
    """Work and heat from the energy levels alone. Vs[0]=0 ... Vs[-1]=V_f."""
    w=[2*eta(V) for V in Vs]; W=mp.mpf(0); Q=mp.mpf(0)
    for i in range(len(Vs)-1):
        p=popV(Vs[i]); W+=(w[i+1]-w[i])*p; Q+=w[i+1]*(popV(Vs[i+1])-p)
    return W,Q,w
ok=True; maxres=0
for Vs in ([0,0.9],[0,0.5,0.9],[0,0.2,0.7,0.99,0.999]):
    Vs=[mp.mpf(str(v)) for v in Vs]; W,Q,w=protocol(Vs)
    E=w[-1]*popV(Vs[-1])
    first=abs(W+Q-E)
    F=lambda x:-mp.log(1+mp.e**(-x))
    dF=F(w[-1])-F(w[0])
    diss=W-dF; sumD=sum(D_V(Vs[i],Vs[i+1]) for i in range(len(Vs)-1))
    entropy_prod=(S(Vs[-1])-S(Vs[0]))-Q   # dS_system + dS_bath, T=1, Q is heat into the system
    maxres=max(maxres,first,abs(diss-sumD),abs(entropy_prod-sumD))
verdict("first law W+Q=dE; W-dF = sum D; system+bath entropy change = sum D",maxres<1e-40,mp.nstr(maxres,3))
# Landauer accounting: raising, then lowering the gap to 0 at frozen state returns -w_f eps
V=mp.mpf("0.999"); e=popV(V); Vs=[mp.mpf(0),V]; W,Q,w=protocol(Vs); h=S(V)
verdict("net work = ln 2 - h(eps) + sum D",abs((W-w[-1]*e)-((mp.log(2)-h)+D_V(mp.mpf(0),V)))<1e-40)
# 5b. Einstein-addition form: D(V || V+xi) = ln gamma(xi) + ln(1 + V xi) - V artanh xi, with V+xi = (V+xi)/(1+V xi)
res=0
for V,xi in [("0","0.5"),("0.3","0.4"),("0.9","0.09"),("0.999","0.5"),("0.5","-0.2")]:
    V,xi=mp.mpf(V),mp.mpf(xi); W2=(V+xi)/(1+V*xi)
    res=max(res,abs(D_V(V,W2)-(mp.log(gam(xi))+mp.log(1+V*xi)-V*mp.atanh(xi))))
verdict("D(V||V plus xi) = ln gamma(xi) + ln(1+V xi) - V artanh xi",res<1e-40,mp.nstr(res,3))
# 5c. Nernst form: heat capacity C = beta^2 Var(E) = eta^2/gamma^2 = Var(K), K = -ln rho; S and C vanish at V=1; peak at eta tanh eta = 1
res=0
for V in map(mp.mpf,("0.1","0.5","0.9","0.9999")):
    p1=popV(V); e=eta(V); w=2*e           # gap in units of T
    varE=w**2*p1*(1-p1); dSdlnT=-mp.diff(lambda lt:S(mp.tanh(e*mp.e**(-lt))),0)*(-1)   # C = dS/d ln T, T scaled from 1
    varK=p1*mp.log(p1)**2+(1-p1)*mp.log(1-p1)**2-S(V)**2
    tgt=e**2/gam(V)**2
    res=max(res,abs(varE-tgt),abs(varK-tgt),abs(dSdlnT-tgt))
verdict("C = beta^2 Var(E) = dS/dlnT = Var(-ln rho) = eta^2/gamma^2",res<1e-25,mp.nstr(res,3))
et=mp.findroot(lambda e:e*mp.tanh(e)-1,1.2); cmax=et**2/mp.cosh(et)**2
verdict("C peak at eta tanh eta = 1 has value 0.43923",abs(cmax-mp.mpf("0.43923"))<1e-5,mp.nstr(cmax,6))
# 5d. No floor per unit Fisher information. One step: ln gamma < gamma^2/2. Ornstein-Uhlenbeck: sigma/(g_F/2) = 2(v/D)(mdot^2+sdot^2)/(mdot^2+2 sdot^2), by quadrature on a Gaussian
Vg=[mp.mpf(i)/1000 for i in range(0,1000)]
verdict("one-step ln gamma < gamma^2/2 for all tested V",all(mp.log(gam(v))<gam(v)**2/2 for v in Vg))
def ou_ratio(k,Dc,m,v):
    mp.mp.dps=25
    mdot=-k*m; vdot=-2*k*v+2*Dc; sd=mp.sqrt(v); sdot=vdot/(2*sd)
    pg=lambda x:mp.e**(-(x-m)**2/(2*v))/mp.sqrt(2*mp.pi*v)
    dtp=lambda x:pg(x)*((x-m)*mdot/v+((x-m)**2/v-1)*vdot/(2*v))
    J=lambda x:-k*x*pg(x)-Dc*(-(x-m)/v)*pg(x)
    a=m-12*sd; b=m+12*sd; pts=[a,m-sd,m,m+sd,b]
    gF=mp.quad(lambda x:dtp(x)**2/pg(x),pts); sig=mp.quad(lambda x:J(x)**2/(pg(x)*Dc),pts)
    pred=2*(v/Dc)*(mdot**2+sdot**2)/(mdot**2+2*sdot**2); r=sig/(gF/2); mp.mp.dps=60
    return r,pred
ok=True
for k_,D_,m_,v_ in [(1,1,0,mp.mpf("0.25")),(1,1,0,4),(1,1,2,1),(1,1,5,mp.mpf("0.5")),(2,mp.mpf("0.5"),1,2)]:
    r,pr=ou_ratio(mp.mpf(k_),mp.mpf(D_),mp.mpf(m_),mp.mpf(v_)); ok&=abs(r-pr)<1e-10 and (v_/D_-1e-10<=r<=2*v_/D_+1e-10)
verdict("Ornstein-Uhlenbeck ratio matches the closed form and lies between v/D and 2v/D",ok)
# 6. Optimal N-step schedule.# 6. Optimal N-step schedule. x = ln((1-p)/p) = 2 eta = w/T, p = excited population. D stays accurate at huge x.
mp.mp.dps=120
pop=lambda x:1/(1+mp.e**x)
def D_x(xa,xb):
    """D(p_a||p_b) from the logits, as p_a (xb - xa) + ln((1+e^-xb)/(1+e^-xa)), the exact Bregman form."""
    return pop(xa)*(xb-xa)+mp.log1p(mp.e**(-xb))-mp.log1p(mp.e**(-xa))
_chk=max(abs(D_x(mp.log((1-a)/a),mp.log((1-b)/b))-D_pop(a,b)) for a,b in [(mp.mpf("0.5"),mp.mpf("0.01")),(mp.mpf("0.2"),mp.mpf("1e-9")),(mp.mpf("0.01"),mp.mpf("0.3"))])
verdict("D from logits equals D from populations",_chk<1e-60,mp.nstr(_chk,3))
def shoot(x1,N,cap):
    """Stationarity of the interior points gives x_{i+1} = x_i + (p_{i-1}-p_i)/(p_i(1-p_i)): rapidity step = gamma^2 times the previous visibility step."""
    xs=[mp.mpf(0),x1]
    for i in range(1,N):
        pm,pi=pop(xs[i-1]),pop(xs[i])
        nxt=xs[i]+(pm-pi)/(pi*(1-pi))
        xs.append(nxt)
        if nxt>cap: break
    return xs
def fN(N,xf):
    if N==1: return D_x(mp.mpf(0),xf),[mp.mpf(0),xf]
    lo,hi=mp.mpf(0),xf
    for _ in range(mp.mp.prec+40):
        mid=(lo+hi)/2; xs=shoot(mid,N,xf*(1+mp.mpf(10)**-3))
        if len(xs)<N+1 or xs[N]>xf: hi=mid
        else: lo=mid
    xs=shoot(lo,N,mp.inf); xs[N]=xf
    return sum(D_x(xs[i],xs[i+1]) for i in range(N)),xs
logit_of=lambda e:mp.log((1-e)/e)
# 6a N=1 closed form
for e in map(mp.mpf,("0.1","1e-6","1e-200")):
    t,_=fN(1,logit_of(e)); verdict(f"N=1 at eps={mp.nstr(e,3)} equals -(1/2) ln(4 eps(1-eps))",abs(t+mp.log(4*e*(1-e))/2)<1e-60)
# 6b optimality: route 2, independent of the recursion, a grid DP over final logit, and route 3, perturbation of the optimal schedule
import numpy as np
def dp(Nmax,xf,points=4000):
    g=float(xf)*(np.linspace(0,1,points+1)**2); p=1/(1+np.exp(g)); lq=np.log1p(np.exp(-g))
    best=np.full(points+1,np.inf); best[0]=0.0; out={}
    for N in range(1,Nmax+1):
        new=np.empty(points+1)
        for j in range(points+1):
            new[j]=(best[:j+1]+p[:j+1]*(g[j]-g[:j+1])+lq[j]-lq[:j+1]).min()
        best=new; out[N]=best[points]
    return out
print("\nTable: minimal dissipated work / kT for N steps",flush=True)
Ns=(1,2,3,4,6,8,16,32)
print("eps      "+"  ".join(f"N={n:<6}" for n in Ns),flush=True)
agree=0.0; pert_ok=True; lb_ok=True; table={}
for e in ("1e-1","1e-2","1e-3","1e-6","1e-9"):
    xf=logit_of(mp.mpf(e)); L=mp.asin(1-2*mp.mpf(e)); ref=dp(32,xf); row=[]
    for n in Ns:
        t,xs=fN(n,xf); row.append(t); agree=max(agree,float(t)-ref[n] if ref[n]<float(t) else 0.0)
        agree=max(agree,abs(float(t)-ref[n]) if n<=8 else 0.0)
        if n<=8:
            for k in range(1,n):
                for sg in (1,-1):
                    ys=list(xs); ys[k]=xs[k]*(1+sg*mp.mpf("1e-4"))
                    pert_ok&=sum(D_x(ys[i],ys[i+1]) for i in range(n))>=t
        lb_ok&=t>=L**2/(2*n)
    table[e]=row; print(e.ljust(8)+"  ".join(mp.nstr(t,4).ljust(8) for t in row),flush=True)
verdict("recursion optimum agrees with the grid DP (N<=8)",agree<3e-3,f"max diff {agree:.2e}")
verdict("recursion optimum is a local minimum under perturbation of each interior point",pert_ok)
verdict("bound f_N >= L^2/(2N) holds on the table",lb_ok)
# the pointwise inequality behind it: D(V1||V2) >= (1/2)(arcsin V2 - arcsin V1)^2 for 0 <= V1 <= V2, on random pairs, and it fails for inward steps
rng=np.random.default_rng(20261031)
e1=rng.uniform(0,20,400000); e2=e1+rng.exponential(2.0,400000)
v1,v2=np.tanh(e1),np.tanh(e2)
dd=np.log(np.cosh(e2)/np.cosh(e1))-v1*(e2-e1)
ph=2*np.arctan(np.tanh(e2/2))-2*np.arctan(np.tanh(e1/2))  # gd(e2)-gd(e1), accurate near V=1
gap=dd-0.5*ph**2
verdict("pointwise D >= (1/2) dphi^2 on 400000 outward pairs",gap.min()>-1e-9,f"min {gap.min():.2e}")
a,b=mp.mpf("0.99"),mp.mpf("0")
verdict("the pointwise inequality fails for an inward step, so monotonicity is needed",D_V(a,b)<(mp.asin(a)-mp.asin(b))**2/2,mp.nstr(D_V(a,b)-(mp.asin(a)-mp.asin(b))**2/2,4))
# the geodesic schedule at fixed N costs linearly in ln(1/eps), slope sin^2(pi/4N), far above the optimum
ok=True
for n in (2,3,4):
    lam=mp.mpf(10)**4; xf=lam; L=mp.pi/2-2*mp.sqrt(mp.e**(-lam))
    xs=[2*mp.atanh(mp.sin(i*L/n)) for i in range(n)]+[xf]
    c=sum(D_x(xs[i],xs[i+1]) for i in range(n)); pred=mp.sin(mp.pi/(4*n))**2
    t,_=fN(n,xf); print(f"N={n}: geodesic cost/Lambda {mp.nstr(c/lam,6)}, sin^2(pi/4N) {mp.nstr(pred,6)}, optimum {mp.nstr(t,5)}",flush=True)
    ok&=abs(c/lam-pred)<1e-3 and t<c
verdict("geodesic slope at fixed N is sin^2(pi/4N), and the optimum is below it",ok)
# 6c continuum limit
ok=True
for e in ("1e-1","1e-3"):
    xf=logit_of(mp.mpf(e)); L=mp.asin(1-2*mp.mpf(e)); vals=[]
    mp.mp.dps=400
    for n in (32,64,128):
        t,_=fN(n,logit_of(mp.mpf(e))); vals.append(n*t/(L**2/2))
    mp.mp.dps=120
    print(f"eps={e}: N f_N/(L^2/2) at N=32,64,128:",[mp.nstr(v,6) for v in vals],flush=True)
    ok&=abs(vals[2]-1)<abs(vals[1]-1)<abs(vals[0]-1)
verdict("N f_N approaches L^2/2 with shrinking error",ok)
# schedule check: the optimal interior points approach V_i = sin(i L/N)
xf=logit_of(mp.mpf("1e-1")); mp.mp.dps=400; t,xs=fN(64,logit_of(mp.mpf("1e-1"))); L=mp.asin(1-2*mp.mpf("1e-1"))
dev=max(abs(mp.tanh(xs[i]/2)-mp.sin(i*L/64)) for i in range(65)); mp.mp.dps=120
verdict("optimal schedule at N=64 is within 0.01 of V_i = sin(i L/N)",dev<0.01,mp.nstr(dev,3))
# 6d iterated-log asymptotics at fixed N, far below any physical eps. Predicted constants c_1=-ln2, c_N=(1-ln2)/2
c2=(1-mp.log(2))/2
def itlog(N,x):
    v=x
    for _ in range(N-1): v=mp.log(v)
    return v
print("\nf_N - (1/2) ln^(N)(1/eps), with target c_1=%s, c_N=%s, at Lambda=ln(1/eps):"%(mp.nstr(-mp.log(2),5),mp.nstr(c2,5)),flush=True)
ok=True
for N,lams in ((1,("1e2","1e6","1e12")),(2,("1e3","1e6","1e12","1e24","1e48")),(3,("1e6","1e24","1e96","1e384")),(4,("1e24","1e96","1e384")),(5,("1e96","1e384"))):
    r=[]
    for lam in lams:
        lam=mp.mpf(lam); mp.mp.dps=int(max(120,2*mp.log10(lam)+80))   # shooting needs more digits than the target has
        t,_=fN(N,lam); r.append(t-itlog(N,lam)/2); mp.mp.dps=120
    print(N,lams,[mp.nstr(v,6) for v in r],flush=True)
    tgt=-mp.log(2) if N==1 else c2
    ok&=abs(r[-1]-tgt)<=abs(r[0]-tgt)+mp.mpf("1e-30")
    if N<=2: ok&=abs(r[-1]-tgt)<1e-3
verdict("deviation from the iterated-log form shrinks toward the predicted constant",ok)
# 6d2 where the dissipation sits: last step tends to 1/2 at N=2, to 0 at N>=3
mp.mp.dps=120
t2,xs2=fN(2,mp.mpf("1e12")); last2=D_x(xs2[1],xs2[2])
mp.mp.dps=300
t3,xs3=fN(3,mp.mpf("1e96")); last3=D_x(xs3[2],xs3[3]); first3=D_x(xs3[0],xs3[1])
print(f"N=2 last step {mp.nstr(last2,6)}; N=3 last step {mp.nstr(last3,4)}, first step {mp.nstr(first3,5)} of {mp.nstr(t3,5)}",flush=True)
verdict("last step: 1/2 at N=2, small at N=3, and the first step carries the divergence",abs(last2-mp.mpf(1)/2)<1e-3 and last3<0.01 and first3/t3>0.7)
mp.mp.dps=120
# 6e headline numbers at extreme eps
print("\nHeadline: dissipated work / kT at extreme eps",flush=True)
heads={}
for lam,name in ((mp.log(10)*3,"1e-3"),(mp.log(10)*6,"1e-6"),(mp.log(10)*100,"1e-100"),(mp.log(10)*1000,"1e-1000"),(mp.log(10)*10**6,"1e-1000000")):
    row=[]
    for N in (1,2,3,4,5,6):
        t,_=fN(N,lam); row.append(t)
    heads[name]=row; print(name.ljust(12)+"  ".join(mp.nstr(t,4).ljust(8) for t in row),flush=True)
# 6f log-star schedule, upper bound of the step-count theorem: lambda_j = 2 ln lambda_{j+1} descending until lambda <= 8; three optimal steps before that
head,_=fN(3,mp.log(mp.e**8-1))          # f_3(e^-8), since logit(e^-8) = ln(e^8 - 1)
tailbound=mp.mpf(0); l=mp.mpf(8)
for _ in range(3):
    tailbound+=1/l+2*mp.e**(-l); l=mp.e**(l/2)
tailbound+=mp.mpf(10)**-100   # the remaining terms are 1/l + 2 e^-l at l = exp(e^27/2) and beyond, far below this; exp(-l) itself is not computable there
print("head f_3(e^-8) =",mp.nstr(head,6)," tail bound =",mp.nstr(tailbound,6)," total =",mp.nstr(head+tailbound,6),flush=True)
star=mp.ceil((head+tailbound)*100)/100
def logstar(y):
    k=0
    while y>1: y=mp.log(y); k+=1
    return k
def lamsched(lam):
    xs=[lam]
    while xs[-1]>8: xs.append(2*mp.log(xs[-1]))
    return xs[::-1]
ok=True
print("\nname, N used, log*(1/eps)+1, total dissipation of the explicit schedule",flush=True)
for lam,name in ((mp.log(10)*6,"1e-6"),(mp.log(10)*100,"1e-100"),(mp.log(10)*10**6,"1e-1000000"),(mp.mpf(10)**1000,"exp(-1e1000)")):
    ls=lamsched(lam); J=len(ls)-1
    xlog=[l+mp.log1p(-mp.e**(-l)) for l in ls]     # logit from lambda = ln(1/p)
    tail=sum(D_x(xlog[i],xlog[i+1]) for i in range(J)); h,_=fN(3,xlog[0]); total=h+tail
    lst=logstar(lam)+1
    print(name.ljust(14),J+3,lst+1,mp.nstr(total,5),flush=True); ok&=total<star and J+3<=lst+1
verdict("explicit schedule stays below the stated constant within log*(1/eps)+1 steps",ok,mp.nstr(star,3))
# the head cases of the upper bound, and the step count N_1 against log*
verdict("f_2(1/10) < the constant",fN(2,logit_of(mp.mpf("0.1")))[0]<star)
E=[mp.mpf(1)]
for _ in range(3): E.append(mp.e**E[-1])
c=1+mp.log(2)
verdict("B=1 lower-bound hypotheses hold with k=1",E[1]>=mp.log(2)+2*mp.log(c) and E[2]*(1-1/c)>=2*mp.log(c))
s_=mp.mpf(8); t_=E[1]; ok=True
for _ in range(3):
    ok&=s_/2-mp.log(2)>=t_; s_=mp.e**(s_/2); t_=mp.e**t_
verdict("s_k/2 - ln 2 >= E_{k+1} for the first terms, and the slack grows",ok)
ok=True; print("\neps  N_1  log*(1/eps)",flush=True)
for lam,name in ((mp.log(10),"1e-1"),(mp.log(10)*3,"1e-3"),(mp.log(10)*6,"1e-6"),(mp.log(10)*100,"1e-100"),(mp.log(10)*1000,"1e-1000"),(mp.log(10)*10**6,"1e-1000000")):
    n=1
    while fN(n,lam)[0]>1: n+=1
    ls=logstar(mp.e**lam) if lam<1e4 else logstar(lam)+1
    print(name.ljust(12),n,ls,flush=True); ok&=ls-2<=n<=ls+1
verdict("N_1 lies within the proved bounds log*-2 and log*+1 at every tested eps",ok)
# outputs for the paper
def fmt(v):
    v=mp.mpf(v)
    if v>=1000: return "{:,}".format(int(mp.nint(v))).replace(",","{,}")
    if v>=100: return mp.nstr(v,4)
    return mp.nstr(v,3)
A=[fN(n,logit_of(mp.mpf("1e-6")))[0] for n in (1,2,3)]
w=["% generated by checks/three_laws_numbers.py; do not edit",
 "\\newcommand{\\fAone}{%s}"%mp.nstr(A[0],2),"\\newcommand{\\fAtwo}{%s}"%mp.nstr(A[1],2),"\\newcommand{\\fAthree}{%s}"%mp.nstr(A[2],2),
 "\\newcommand{\\starBound}{%s}"%mp.nstr(star,2)]
open(os.path.join(HERE,"..","numbers.tex"),"w").write("\n".join(w)+"\n")
t=["\\begin{table}[t]","\\centering\\small","\\begin{tabular}{l"+"r"*8+"}","\\toprule","$\\varepsilon$ & "+" & ".join(f"$N={n}$" for n in Ns)+"\\\\","\\midrule"]
for e,row in table.items():
    ee=e.replace("1e-","10^{-")+"}"
    t.append(f"${ee}$ & "+" & ".join(fmt(v) for v in row)+"\\\\")
t+=["\\bottomrule","\\end{tabular}",
 "\\caption{Minimal dissipated work $f_N(\\varepsilon)$ in units of $kT$. The Landauer cost $\\ln2-S(\\varepsilon)$ is additional; see \\eqref{eq:landauer}.}","\\label{tab:fN}","\\end{table}"]
t2=["\\begin{table}[t]","\\centering\\small","\\begin{tabular}{l"+"r"*6+"}","\\toprule","$\\varepsilon$ & "+" & ".join(f"$N={n}$" for n in (1,2,3,4,5,6))+"\\\\","\\midrule"]
names={"1e-3":"10^{-3}","1e-6":"10^{-6}","1e-100":"10^{-100}","1e-1000":"10^{-1000}","1e-1000000":"10^{-10^{6}}"}
for name,row in heads.items():
    t2.append(f"${names[name]}$ & "+" & ".join(fmt(v) for v in row)+"\\\\")
t2+=["\\bottomrule","\\end{tabular}",
 "\\caption{The same quantity at extreme $\\varepsilon$, far beyond physical reach, showing how little the optimum grows at fixed $N\\ge2$.}","\\label{tab:extreme}","\\end{table}"]
open(os.path.join(HERE,"..","table_fN.tex"),"w").write("\n".join(t)+"\n\n"+"\n".join(t2)+"\n")
print("\nOVERALL:", "ALL PASS" if not FAIL else "FAILURES: "+"; ".join(FAIL)); sys.exit(1 if FAIL else 0)
