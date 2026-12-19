#!/bin/sh
# Build only the eight optional pages. All figures and tables are embedded.
set -eu
umask 077
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p build
for pass in 1 2
do
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error \
        -output-directory=build supplement.tex > "build/pass-$pass.txt" || {
        tail -40 "build/pass-$pass.txt" >&2
        exit 1
    }
done
if grep -E 'Overfull|Missing character|undefined references|undefined citations|Reference .* undefined|Citation .* undefined|multiply defined' build/pass-2.txt
then
    echo 'Inspect the typesetting log in build/.' >&2
    exit 1
fi
grep -Eq '[(]8 pages,' build/pass-2.txt || {
    echo 'Expected eight separate supplementary pages.' >&2
    exit 1
}
cp build/supplement.pdf supplement.pdf
printf '%s\n' 'Built supplement.pdf'
