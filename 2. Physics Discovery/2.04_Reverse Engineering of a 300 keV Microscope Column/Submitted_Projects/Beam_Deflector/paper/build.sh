#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p build
for item in main supplement
do
    case "$item" in
        main) name=Geometry-paper ;;
        supplement) name=supplement ;;
    esac
    for pass in 1 2
    do
        pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error \
          -output-directory=build -jobname="$name" "$item.tex" > "build/$item-$pass.txt"
    done
    if grep -Eq 'Overfull|undefined references|undefined citations|multiply defined|Missing character' "build/$item-2.txt"; then
        echo "Please inspect layout warnings in build/$item-2.txt" >&2
        exit 1
    fi
    if ! grep -Eq '[(]2 pages,' "build/$item-2.txt"; then
        echo "Expected two pages in $name.pdf. See build/$item-2.txt" >&2
        exit 1
    fi
    cp "build/$name.pdf" "$name.pdf"
done

