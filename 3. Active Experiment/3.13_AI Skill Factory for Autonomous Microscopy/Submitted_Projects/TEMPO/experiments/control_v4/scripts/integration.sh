#!/bin/bash
set -e
shasum -a 256 -c experiments/configurations/integrated.sha256
for lo in 1 4 7 10; do
 bash experiments/scripts/session.sh group_$lo integrated_skills "$lo" "$((lo+2))" fhapr
done
