#!/bin/sh
# Fetches TEM-view at the version the organisers pinned, and their hackathon kit (which holds the mystery-A data and the
# scorer). Neither is part of this repository.
set -e
cd "$(dirname "$0")/.."
mkdir -p external && cd external
[ -d TEM-view-hackathon-2026 ] || git clone -q https://github.com/Advanced-EM/TEM-view-hackathon-2026.git
git -C TEM-view-hackathon-2026 checkout -q 8cc3755640e0c2b881a4c56113390a2a989ed2cc
[ -d TEM-view ] || git clone -q https://github.com/Advanced-EM/TEM-view.git
git -C TEM-view checkout -q "$(cat TEM-view-hackathon-2026/TEMVIEW_COMMIT)"
echo "TEM-view $(git -C TEM-view rev-parse --short HEAD) and the kit are ready"
