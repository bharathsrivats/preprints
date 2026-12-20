"""Build README.md from papers.csv, the one place where DOIs are recorded."""
import csv
rows = list(csv.DictReader(open("papers.csv", encoding="utf-8")))
out = ["# Preprints by Bharath G. Srivats", "",
       "Current versions of the open preprints, with source and check scripts where they were published. "
       "Author ORCID: [0009-0004-7889-6502](https://orcid.org/0009-0004-7889-6502).", "",
       "The earlier Zenodo records are no longer available, so their DOIs (10.5281/zenodo...) no longer lead to the files. "
       "Use the DOI below where one is given, and this repository otherwise.", "",
       "| Paper | DOI | Status | Earlier Zenodo DOI |", "|---|---|---|---|"]
for r in rows:
    d = f"[{r['new_doi']}](https://doi.org/{r['new_doi']})" if r["new_doi"] else "pending"
    out.append(f"| [{r['title']}](pdf/{r['file']}) | {d} | {r['status']} | {r['old_zenodo_doi']} |")
out += ["", "Related repositories: [Lean 4 proofs](https://github.com/bharathsrivats/fisher-lorentz-formalization) · "
        "[Wright-Fisher code](https://github.com/bharathsrivats/popgen-fisher-code)", "",
        "`sources/` holds the LaTeX and check scripts for the area-law, Lean and three-laws papers, and the verification script for the speed-limit paper.", "",
        "To update a DOI, edit `papers.csv` and run `python3 make_readme.py`.", "",
        "## Licence", "", "Papers and their sources: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).", ""]
open("README.md", "w", encoding="utf-8").write("\n".join(out))
