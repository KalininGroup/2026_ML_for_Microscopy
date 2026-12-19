#!/usr/bin/env bash
# Stop a member lot once it has written its first member.
#
# The seed-777 pool needs three members (an odd count gives a proper median),
# and the CPU is the bottleneck for the seed-5 pool, which is the decisive
# third seed.  This watcher frees the box as soon as the extra member lands.
set -uo pipefail

TARGET="$1"          # file that appears when the member is done
PID="$2"             # process to stop when it appears

while true; do
    if [ -f "$TARGET" ]; then
        sleep 5
        kill "$PID" 2>/dev/null && echo "$(date +%H:%M:%S) detenido $PID (miembro listo)"
        exit 0
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "$(date +%H:%M:%S) $PID ya no existe"
        exit 0
    fi
    sleep 20
done
