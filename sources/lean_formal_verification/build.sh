#!/bin/zsh
# Named preprint and anonymous ITP version. Run checks/itp_numbers.py first.
cd "$(dirname "$0")"
for m in main_named main_anonymous; do tectonic --keep-logs -c minimal $m.tex 2>&1 | grep -E "^error" ; tectonic --keep-logs -c minimal $m.tex 2>&1 | grep -E "^error"; pdfinfo $m.pdf | grep Pages; done
