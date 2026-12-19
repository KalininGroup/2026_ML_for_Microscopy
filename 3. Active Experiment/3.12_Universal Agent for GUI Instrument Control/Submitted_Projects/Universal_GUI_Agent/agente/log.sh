#!/usr/bin/env bash
# Uso: log.sh <runs/x.log> ... : una linea por tarea de las pruebas en marcha o acabadas
for f in "$@"; do echo "== $f"; sed -nE 's/.*"layout_seed": ([0-9]+).*"task": "([a-z_]+)".*"ok": ([a-z0-9.]+), "note": "([^"]*)", "error": (null|"[^"]{0,200}).*"seconds": ([0-9.]+).*/\1 \2 \3 \4 | \5 \6s/p; /score|failed/p' "$f" | grep -v '^{'; done
