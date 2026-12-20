#!/usr/bin/env python3
"""Every number in the paper. Windows in exact fractions and decimals by two routes; library metrics measured from the Lean tree.
Writes ../metrics.tex and ../table_windows.tex. Verdicts from residuals."""
import os, re, subprocess, sys
from fractions import Fraction as Fr
import mpmath as mp
mp.mp.dps=30; FAIL=[]
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"..")
LEAN=os.environ.get("LEAN_TREE","/tmp/fisher-lorentz-lean")
def verdict(n,ok,d=""):
    print(("PASS  " if ok else "FAIL  ")+n+("  "+d if d else ""))
    if not ok: FAIL.append(n)
# windows, spacetime dimension d = n + 1
def al_closed(n): return Fr(1,4*n)                 # 4 n |J| < 1
def al_exact(n): return -mp.log(1-mp.mpf(1)/(2*n))/2   # 2 n p < 1, p = 1 - exp(-2J)
def cl_closed(n): return Fr(1,16*(2*n-1))          # 4 (2n-1) 4 |J| < 1
def cl_exact(n): return -mp.log(1-mp.mpf(1)/(4*(2*n-1)))/4  # 4 (2n-1) p < 1, p = 1 - exp(-4J)
def lgt(d): return Fr(1,32*(d-1))
def bisect(F,lo,hi):
    for _ in range(200):
        m=(lo+hi)/2
        if F(m)<0: lo=m
        else: hi=m
    return (lo+hi)/2
ok=True
for n in (1,2,3,4):
    a=bisect(lambda J:2*n*(1-mp.e**(-2*J))-1,mp.mpf(0),mp.mpf(5)); c=bisect(lambda J:4*(2*n-1)*(1-mp.e**(-4*J))-1,mp.mpf(0),mp.mpf(5))
    ok&=abs(a-al_exact(n))<1e-20 and abs(c-cl_exact(n))<1e-20
    ok&=al_exact(n)>mp.mpf(al_closed(n).numerator)/al_closed(n).denominator and cl_exact(n)>mp.mpf(cl_closed(n).numerator)/cl_closed(n).denominator
verdict("windows: closed form equals bisection, and the exact window contains the closed one",ok)
verdict("clustering closed window exceeds the lgt window for every d >= 2",all(cl_closed(d-1)>lgt(d) for d in range(2,60)))
rows=[]
for d in (2,3,4):
    n=d-1; rows.append((d,al_closed(n),al_exact(n),cl_closed(n),cl_exact(n),lgt(d)))
    print(f"d={d}: area {al_closed(n)} ({mp.nstr(al_exact(n),5)}), clustering {cl_closed(n)} ({mp.nstr(cl_exact(n),5)}), lgt {lgt(d)}; hand SU(2) {Fr(2,d-1)}")
tb=["\\begin{tabular}{rllll}","\\toprule","$d$ & Thm.~\\ref{thm:area} (exact) & Thm.~\\ref{thm:gap} (exact) & \\texttt{lgt} \\cite{lgt} & by hand, $\\mathrm{SU}(2)$ \\cite{note}\\\\","\\midrule"]
for (d,a,ae,c,ce,l) in rows:
    tb.append(f"{d} & ${a}$ (${mp.nstr(ae,4)}$) & ${c}$ (${mp.nstr(ce,4)}$) & ${l}$ & ${Fr(2,d-1)}$\\\\")
tb+=["\\bottomrule","\\end{tabular}"]; open(os.path.join(OUT,"table_windows.tex"),"w").write("\n".join(tb)+"\n")
# metrics measured from the Lean tree
def loc(path):
    with open(os.path.join(LEAN,path),encoding="utf-8") as f: return sum(1 for _ in f)
conf=["Expansion","Lattice","GaugeInvariance","Bonds","Twist","AreaLaw","Clustering","SpecialUnitary","Instances","Audit"]
m={}
for f in conf: m["loc"+f]=loc(f"Confinement/{f}.lean")
m["locConfinement"]=sum(m["loc"+f] for f in conf)
def closure(start):
    seen=set(); st=[start]; tot=0
    while st:
        mm=st.pop()
        if mm in seen: continue
        seen.add(mm); pp=os.path.join(LEAN,mm.replace(".","/")+".lean")
        if not os.path.exists(pp): continue
        tt=open(pp,encoding="utf-8").read(); tot+=tt.count("\n")
        st+=re.findall(r"^\s*import\s+(Confinement[\w.]*)",tt,re.M)
    return tot,seen
m["locAreaCone"],_cone=closure("Confinement.SpecialUnitary")   # the same measure as the Eriksson figure: the import closure of the file holding the SU(N) area law
print("our import closure:",m["locAreaCone"],sorted(_cone))
def decls(paths):
    n=0
    for p in paths:
        s=open(os.path.join(LEAN,p),encoding="utf-8").read(); n+=len(re.findall(r"^(?:theorem|lemma)\s",s,flags=re.M))
    return n
m["declConfinement"]=decls([f"Confinement/{f}.lean" for f in conf])
fl=sorted(x for x in os.listdir(os.path.join(LEAN,"FisherLorentz")) if x.endswith(".lean"))
m["locFisher"]=sum(loc(f"FisherLorentz/{x}") for x in fl)
m["modFisher"]=len([x for x in fl if x not in("AxiomGate.lean","Audit.lean")])
m["declFisher"]=decls([f"FisherLorentz/{x}" for x in fl])
env=dict(os.environ); env["PATH"]=os.path.expanduser("~/.elan/bin")+":"+env["PATH"]
out="" if os.environ.get("NOLAKE") else subprocess.run(["lake","build"],cwd=LEAN,capture_output=True,text=True,env=env).stdout
g={b:a for a,b in re.findall(r"axiom gate passed: (\d+) theorems under (\w+)",out)}
print("gates:",g)
m["gateConfinement"]=int(g.get("Confinement",0)); m["gateFisher"]=int(g.get("FisherLorentz",0)); m["gateTotal"]=m["gateConfinement"]+m["gateFisher"]
m["gateYM"]=int(g.get("YMStatement",0)); m["gateYMR"]=int(g.get("YMReview",0)); m["gateTotal"]+=m["gateYM"]+m["gateYMR"]
ym=sorted(x for x in os.listdir(os.path.join(LEAN,"YMStatement")) if x.endswith(".lean")); m["locYM"]=sum(loc(f"YMStatement/{x}") for x in ym)
verdict("all four libraries report the gate",all(k in g for k in ("Confinement","FisherLorentz","YMStatement","YMReview")))
# prior-art ranges at d = 4. Eriksson: (16d+1)^2 sigma < 1 and rho exp(16 d K) <= sigma^2 with K >= 0, rho = exp(|beta_W|) - 1, forcing rho < (16d+1)^-4
d=4; a65=16*d+1
forced_closed=mp.log(1+mp.mpf(1)/a65**4)
def feasible(b):
    rho=mp.e**b-1; sig=(1-mp.mpf(10)**-25)/a65**2   # the largest sigma that hrs allows, up to rounding; K >= 0 only tightens hrho
    return rho<=sig**2
lo,hi=mp.mpf(0),mp.mpf(1)
for _ in range(200):
    mid=(lo+hi)/2
    if feasible(mid): lo=mid
    else: hi=mid
verdict("Eriksson forced bound at d=4: closed form equals bisection on his two hypotheses",abs(lo-forced_closed)/forced_closed<1e-15,mp.nstr(forced_closed,6))
ratio=(mp.mpf(1)/12)/forced_closed
verdict("window ratio at d=4 lies between 1.4 and 1.6 million, against the closed window 1/12",1.4e6<ratio<1.6e6,mp.nstr(ratio,6))
verdict("clustering ratio against 1/40000 at d=4 is 500 exactly",Fr(1,80)/Fr(1,40000)==500)
# Eriksson two-plaquette bound, energy Re tr U, so |beta| N_c = |beta_W|. With y = rho' e^(t+eps+1) >= rho e^(t+1): (16d+1)^2 y < 1 and 16 d y/(1-(16d+1)^2 y) <= t force y <= t/(16d + (16d+1)^2 t); rho <= sup_t y e^(-t-1)
_a,_b=mp.mpf(16*d),mp.mpf(a65**2); rho_c=(-_a+mp.sqrt(_a**2+4*_a*_b))/(2*_b)   # stationary point: a - a t - b t^2 = 0
rho_c=rho_c*mp.e**(-rho_c-1)/(16*d+a65**2*rho_c); cl_forced=mp.log(1+rho_c)
_grid=max(mp.mpf(i)/5000*mp.e**(-mp.mpf(i)/5000-1)/(16*d+a65**2*mp.mpf(i)/5000) for i in range(1,5000))
verdict("Eriksson clustering forced bound at d=4: stationary point equals grid maximum, value near 6.9e-5",abs(_grid-rho_c)/rho_c<1e-5 and mp.nstr(cl_forced,2)=="6.9e-5",mp.nstr(cl_forced,5))
ERIK=os.environ.get("ERIK_TREE","")
closure=26828
if ERIK and os.path.isdir(ERIK):
    seen=set(); st=["YangMills.L1_GibbsMeasure.RestrictedGate"]; tot=0
    while st:
        mm=st.pop()
        if mm in seen: continue
        seen.add(mm); pp=os.path.join(ERIK,mm.replace(".","/")+".lean")
        if not os.path.exists(pp): continue
        tt=open(pp,encoding="utf-8").read(); tot+=tt.count("\n")
        st+=re.findall(r"^\s*(?:public\s+)?import\s+(YangMills[\w.]*)",tt,re.M)
    verdict("import closure of RestrictedGate re-measured from the clone",tot==closure,f"{tot} lines, {len(seen)} modules")
else: print("NOTE: clone absent, closure value recorded from the measurement of 31 October 2026 at commit ab5919a")
# the numerical comparison of the trust section: SU(2) on the infinite plane, d = 2
c1=lambda x: mp.besseli(2,x)/mp.besseli(1,x)
viol=0;cells=0
for k in range(1,40):
    J=mp.mpf(k)/100; p=1-mp.e**(-2*J)
    if 2*p>=1: continue
    for R in range(1,9):
        for T in range(1,9):
            cells+=1; viol+=c1(J)**(R*T)>((2*p)**R/(1-2*p))**T
verdict("area-law bound above the exact d=2 SU(2) loop",viol==0,f"cells={cells}, violations={viol}")
m["numCells"]=cells; m["erikLines"]=closure
w=["% generated by checks/itp_numbers.py; do not edit"]
for k,v in m.items(): w.append(f"\\newcommand{{\\{k}}}{{{v:,}}}".replace(",","{,}"))
w.append("\\newcommand{\\erikForced}{5.6\\times10^{-8}}"); w.append("\\newcommand{\\erikRatio}{1.5 million}"); w.append("\\newcommand{\\cfRatio}{500}"); w.append("\\newcommand{\\erikCluster}{6.9\\times10^{-5}}")
verdict("printed values match the computed ones",mp.nstr(forced_closed,2)=="5.6e-8" and round(float(ratio)/1e5)==15)
open(os.path.join(OUT,"metrics.tex"),"w").write("\n".join(w)+"\n")
print(m)
print("\nOVERALL:", "ALL PASS" if not FAIL else "FAILURES: "+"; ".join(FAIL)); sys.exit(1 if FAIL else 0)
