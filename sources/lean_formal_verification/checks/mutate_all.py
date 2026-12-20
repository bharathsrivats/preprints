#!/usr/bin/env python3
"""Deliberate-break pass on the final tree. Each mutation is applied alone, `lake build Confinement` runs, the file is restored.
Class 'must-fail': the build has to fail. Class 'open': the outcome is reported as measured; a survivor names what no control detects.
A no-op control must stay green, so the harness can report success. Verdicts come from build exit codes."""
import os, re, signal, subprocess, sys
TREE=os.environ.get("MUT_TREE","/tmp/fl-mut"); os.chdir(TREE)
env=dict(os.environ); env["PATH"]=os.path.expanduser("~/.elan/bin")+":"+env["PATH"]
L,C,A,S,T="Confinement/Lattice.lean","Confinement/Clustering.lean","Confinement/AreaLaw.lean","Confinement/SpecialUnitary.lean","Confinement/Twist.lean"
def sub(a,b): return lambda s:(s.replace(a,b) if s.count(a)==1 else None)
def whole_proof_sorry(s):
    i=s.find("theorem area_law_SU_exp"); j=s.find(":= by\n",i)
    if i<0 or j<0: return None
    k=re.search(r"\n\n(?=/--|theorem|lemma|end )",s[j:])
    return s[:j]+":= by\n  sorry\n"+s[j+k.start():] if k else None
def append(block): return lambda s:(s.replace("end Confinement",block+"\n\nend Confinement") if s.count("end Confinement")==1 else None)
M=[
("control","no-op: a comment added",A,append("-- control comment")),
("must-fail","Qv: top link at the wrong time",L,sub("ver U x t * hor U x (t + 1) μ * (ver U (x + e μ) t)⁻¹","ver U x t * hor U x t μ * (ver U (x + e μ) t)⁻¹")),
("must-fail","Qh: third link at the wrong site, loop does not close",L,sub("hor U x t μ * hor U (x + e μ) t ν * (hor U (x + e ν) t μ)⁻¹","hor U x t μ * hor U (x + e μ) t ν * (hor U x t μ)⁻¹")),
("must-fail","rectangle: top at the wrong time",L,sub("vline U x t₀ T * hline U x (t₀ + (T : ZMod Lt)) μ R *","vline U x t₀ T * hline U x t₀ μ R *")),
("must-fail","weight: actionV dropped",L,sub("Real.exp (J * (actionH χ U + actionV χ U))","Real.exp (J * actionH χ U)")),
("must-fail","weight: coupling doubled",L,sub("Real.exp (J * (actionH χ U + actionV χ U))","Real.exp (2 * J * (actionH χ U + actionV χ U))")),
("must-fail","gibbs: no division by the partition function",L,sub("∂(linkMeasure μ₀)) /\n    ((∫ U : Link n L Lt → G, wilsonWeight χ J U ∂(linkMeasure μ₀) : ℝ) : ℂ)","∂(linkMeasure μ₀))")),
("must-fail","links: a plaquette missing a link",C,sub("{Sum.inr (x, t), Sum.inl (x, t + 1, μ), Sum.inr (x + e μ, t), Sum.inl (x, t, μ)}","{Sum.inr (x, t), Sum.inl (x, t + 1, μ), Sum.inl (x, t, μ)}")),
("must-fail","area law: pointwise bound with p halved",A,sub("hP χ J p U ≤ (1 - Real.exp (-(2 * |J|))) * (1 + hP χ J p U)","hP χ J p U ≤ (1 - Real.exp (-(2 * |J|))) / 2 * (1 + hP χ J p U)")),
("must-fail","clustering: pointwise bound with p halved",C,sub("gP χ J p ω ≤ (1 - Real.exp (-(4 * |J|))) * (1 + gP χ J p ω)","gP χ J p ω ≤ (1 - Real.exp (-(4 * |J|))) / 2 * (1 + gP χ J p ω)")),
("must-fail","SU(N) window weakened to 4n|J| < 2",S,sub("    (hq : 4 * (n : ℝ) * |βW| < 1) :\n    ‖gibbs (haarSU N) normTr βW\n        (fun U : Link n L Lt → SU N => normTr (rectangle U x t₀ μ R T))‖\n      ≤ ((4","    (hq : 4 * (n : ℝ) * |βW| < 2) :\n    ‖gibbs (haarSU N) normTr βW\n        (fun U : Link n L Lt → SU N => normTr (rectangle U x t₀ μ R T))‖\n      ≤ ((4")),
("must-fail","twist argument: hypothesis ζ ≠ 1 not used",A,sub("  exact (mul_eq_zero.mp h1).resolve_left (sub_ne_zero.mpr hζ.symm)","  exact (mul_eq_zero.mp h1).resolve_left (by simp)")),
("must-fail","degree bound 3(2n-1)",C,sub("((plaqGraph n L Lt).neighborFinset p).card ≤ 4 * (2 * n - 1)","((plaqGraph n L Lt).neighborFinset p).card ≤ 3 * (2 * n - 1)")),
("must-fail","incidence bound n",C,sub("lemma card_incid_le (l : Link n L Lt) : (incid l).card ≤ 2 * n","lemma card_incid_le (l : Link n L Lt) : (incid l).card ≤ n")),
("must-fail","end correction in length_ge_time +2 to +1",C,sub("(linkTime y - linkTime x).valMinAbs.natAbs ≤ w.length + 2","(linkTime y - linkTime x).valMinAbs.natAbs ≤ w.length + 1")),
("must-fail","clustering: time separation removed",C,sub("    (hD : ∀ x ∈ X, ∀ y ∈ Y, D ≤ (linkTime y - linkTime x).valMinAbs.natAbs)\n    (J : ℝ) (hq : ((4 * (2 * n - 1) : ℕ) : ℝ) * (1 - Real.exp (-(4 * |J|))) < 1) :","    (J : ℝ) (hq : ((4 * (2 * n - 1) : ℕ) : ℝ) * (1 - Real.exp (-(4 * |J|))) < 1) :")),
("must-fail","exchange: Y allowed to meet the cluster",C,sub("(A : Finset (Plaq n L Lt)) (hY : ∀ y ∈ Y, y ∉ cluster A X) :","(A : Finset (Plaq n L Lt)) :")),
("must-fail","gate: whole proof of area_law_SU_exp replaced by sorry",S,whole_proof_sorry),
("must-fail","gate: a theorem using a declared axiom",A,append("axiom plantedAxiom : (1 : ℕ) = 1\ntheorem planted_axiom_use : (1 : ℕ) = 1 := plantedAxiom")),
("must-fail","gate: a theorem proved by native_decide",A,append("theorem planted_native : (2 : ℕ) + 2 = 4 := by native_decide")),
("open","actionH: filter μ < ν removed, plaquettes counted twice",L,sub("(Finset.univ : Finset (HP n L Lt)).filter (fun p => p.2.2.1 < p.2.2.2)","(Finset.univ : Finset (HP n L Lt))")),
("open","Qv: orientation reversed",L,sub("ver U x t * hor U x (t + 1) μ * (ver U (x + e μ) t)⁻¹ * (hor U x t μ)⁻¹","hor U x t μ * ver U (x + e μ) t * (hor U x (t + 1) μ)⁻¹ * (ver U x t)⁻¹")),
("open","actionV: real part replaced by imaginary part",L,sub("∑ p : VP n L Lt, (χ (Qv U p)).re","∑ p : VP n L Lt, (χ (Qv U p)).im")),
]
def build_first_error():
    """Run the build and stop at the first Lean error, since one is all a mutation needs. Returns (failed, first error line)."""
    pr=subprocess.Popen(["lake","build","Confinement"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,start_new_session=True)
    first=""
    for line in pr.stdout:
        if line.startswith("error:") and ".lean" in line:
            first=line.strip()[:150]; os.killpg(pr.pid,signal.SIGTERM); break
    pr.stdout.close(); rc=pr.wait()
    return (bool(first) or rc!=0), first
bad=0; surv=[]
for cls,name,f,fn in M:
    s=open(f,encoding="utf-8").read(); s2=fn(s)
    if s2 is None:
        print(f"SKIPPED, pattern not found exactly once: {name}",flush=True); bad+=1; continue
    open(f,"w",encoding="utf-8").write(s2)
    try:
        failed,where=build_first_error()
    finally:
        open(f,"w",encoding="utf-8").write(s)
    if cls=="control": ok=not failed; tag="PASS (control stays green)" if ok else "FAIL (control went red)"
    elif cls=="must-fail": ok=failed; tag="PASS (build failed as it must)" if ok else "FAIL (build still green)"
    else:
        ok=True; tag="DETECTED (build failed)" if failed else "SURVIVED (build green)"
        if not failed: surv.append(name)
    print(f"{tag} [{cls}]: {name}  {where}",flush=True); bad+=(not ok)
r=subprocess.run(["lake","build","Confinement"],capture_output=True,text=True,env=env,timeout=1800)
print("after restore:",[l[:100] for l in r.stdout.splitlines() if "gate passed" in l or "Build completed" in l],"exit",r.returncode,flush=True)
print("survivors:",surv,flush=True)
print("OVERALL:", "ALL PASS" if bad==0 and r.returncode==0 else "FAILURES",flush=True); sys.exit(0 if bad==0 and r.returncode==0 else 1)
