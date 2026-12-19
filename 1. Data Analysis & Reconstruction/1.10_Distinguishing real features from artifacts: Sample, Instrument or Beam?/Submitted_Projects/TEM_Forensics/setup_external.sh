#!/usr/bin/env bash
# Fetch the organizer's kit (data, baseline, scorer) and the TEM-view simulator at the hackathon's pinned commits.
# Nothing from either repository is redistributed here.
set -euo pipefail
mkdir -p external && cd external
[ -d TEM-view-hackathon-2026 ] || git clone -q https://github.com/Advanced-EM/TEM-view-hackathon-2026.git
git -C TEM-view-hackathon-2026 checkout -q 8cc3755640e0c2b881a4c56113390a2a989ed2cc
if [ "${WITH_SIMULATOR:-0}" = "1" ]; then
  [ -d TEM-view ] || git clone -q https://github.com/Advanced-EM/TEM-view.git
  git -C TEM-view checkout -q "$(cat TEM-view-hackathon-2026/TEMVIEW_COMMIT)"
fi
echo "external ready"
