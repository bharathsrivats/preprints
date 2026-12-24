# Preprints by Bharath G. Srivats

Current versions of the open preprints, with source and check scripts where they were published. Author ORCID: [0009-0004-7889-6502](https://orcid.org/0009-0004-7889-6502).

The earlier Zenodo records are no longer available, so their DOIs (10.5281/zenodo...) no longer lead to the files. Use the DOI below where one is given, and this repository otherwise.

| Paper | DOI | Status | Earlier Zenodo DOI |
|---|---|---|---|
| [Formal Verification of Strong-Coupling Gauge Theory and Qubit Information Geometry in Lean 4](pdf/Srivats_Lean4_Formal_Verification_2026.pdf) | pending | SSRN pending | 10.5281/zenodo.23875078 |
| [An explicit area law for SU(2) lattice Yang-Mills theory up to beta_W = 2/(d-1), and a machine-checked area law for SU(N)](pdf/Srivats_Area_Law_SU2_2026.pdf) | pending | SSRN pending | 10.5281/zenodo.23874992 |
| [Three Laws for Stepwise Qubit Reset: Exact Dissipation, an Iterated Logarithm at Fixed Step Number, and the log* Step Count](pdf/Srivats_Three_Laws_Qubit_Reset_2026.pdf) | pending | SSRN pending | 10.5281/zenodo.23875116 |
| [A Modular Speed Limit on the Qubit: Bloch Precession, Saturation, Channel Data-Processing, and the Vanishing of Modular Flow at Pure States](pdf/Srivats_Modular_Speed_Limit_2026.pdf) | pending | SSRN pending | 10.5281/zenodo.20245544 |
| [The Algebra of the Qubit: Fourteen Theorems on I(V) = γ²(V)](pdf/Srivats_Algebra_Of_The_Qubit_2026.pdf) | pending | SSRN pending | 10.5281/zenodo.19639616 |
| [The Lorentz Factor in Binary Classification: Natural Gradient Descent and the Fisher-Lorentz Identity](pdf/Srivats_Natural_Gradient_2026.pdf) | pending | SSRN pending | 10.5281/zenodo.19722236 |
| [From Measurement to Reality: I(V) = γ²(V) and the Geometry of Binary Distinction](pdf/Srivats_From_Measurement_to_Reality_2026.pdf) | [10.2139/ssrn.6512663](https://doi.org/10.2139/ssrn.6512663) | SSRN holds an earlier version; revision pending | 10.5281/zenodo.19388803 |
| [Why Current AI Cannot Be Conscious: A Thermodynamic Criterion from the Fisher-Lorentz Identity](pdf/Srivats_MIC_Consciousness_2026.pdf) | [10.2139/ssrn.6555758](https://doi.org/10.2139/ssrn.6555758) | SSRN holds an earlier version; revision pending | 10.5281/zenodo.19486629 |
| [Fisher Information Is the Squared Lorentz Factor: Why the Qubit Is Special](pdf/Srivats_Fisher_Lorentz_Anchor_2026.pdf) | [10.2139/ssrn.6555718](https://doi.org/10.2139/ssrn.6555718) | SSRN holds an earlier version; revision pending | 10.5281/zenodo.18870606 |

Related repositories: [Lean 4 proofs](https://github.com/bharathsrivats/fisher-lorentz-formalization) · [Wright-Fisher code](https://github.com/bharathsrivats/popgen-fisher-code)

`sources/` holds the LaTeX and check scripts for the area-law, Lean and three-laws papers, and the verification script for the speed-limit paper.

To update a DOI, edit `papers.csv` and run `python3 make_readme.py`.

## Licence

Papers and their sources: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
