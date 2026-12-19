#!/bin/sh
# Offline TeX Live build. Only pre-existing plotted data are used.
set -eu
umask 077
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p build
name=Thermal-Drift-paper
for pass in 1 2
do
    nice -n 19 pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error \
      -output-directory=build -jobname="$name" main.tex > "build/pass-$pass.txt" || {
        tail -40 "build/pass-$pass.txt" >&2
        exit 1
      }
done
if grep -Eq 'Overfull|undefined references|undefined citations|Reference .* undefined|Citation .* undefined|multiply defined' build/pass-2.txt
then
    grep -E 'Overfull|undefined|multiply defined' build/pass-2.txt >&2
    exit 1
fi
grep -Eq '[(]2 pages,' build/pass-2.txt || {
    echo 'Expected exactly two pages. See build/pass-2.txt.' >&2
    exit 1
}
cp "build/$name.pdf" "$name.pdf"
printf '%s\n' "Ready: $name.pdf"
