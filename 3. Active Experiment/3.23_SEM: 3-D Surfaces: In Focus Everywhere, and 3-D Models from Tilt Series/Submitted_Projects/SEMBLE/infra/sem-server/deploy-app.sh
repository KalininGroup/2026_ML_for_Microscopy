#!/usr/bin/env bash
# Copy the web app (the committed state of this repository, plus a fresh client build) to the team server and
# restart it. Run it on your own computer, from anywhere inside a clone of the repository:
#
#   infra/sem-server/deploy-app.sh root@<server-ip>        # asks before it replaces what is deployed
#   infra/sem-server/deploy-app.sh -y root@<server-ip>     # no question
#
# Needs Node and npm on your computer (the server has none: the client is built here and only client/dist is sent).
# It sends the last commit of the branch you have checked out (git archive), not unsaved edits. The repository is
# private, so the server never needs access to GitHub.
# The service itself (mh3-webapp) comes from `WEBAPP=1 bash setup.sh`, see README.md, "Web app".
set -euo pipefail

ASK=1
if [ "${1:-}" = "-y" ]; then ASK=0; shift; fi
target=${1:?usage: deploy-app.sh [-y] root@<server-ip>}
APP_DIR=/opt/mh3/mic-hackathon-team
PORT=8700
cd "$(git rev-parse --show-toplevel)"

branch=$(git rev-parse --abbrev-ref HEAD)
commit=$(git rev-parse HEAD)
if ! git diff --quiet HEAD; then
  echo "Note: you have uncommitted changes. They are not sent (git archive sends the last commit)."
fi

echo "On the server now:  $(ssh "$target" "cat $APP_DIR/DEPLOYED.txt 2>/dev/null | head -1" || true)"
echo "Will deploy:        $branch @ $commit"
if [ "$ASK" = 1 ]; then
  read -r -p "Replace it? [y/N] " answer
  [ "$answer" = y ] || { echo "Cancelled."; exit 1; }
fi

if [ -f client/package.json ]; then
  command -v npm >/dev/null || { echo "npm not found: install Node to build the client" >&2; exit 1; }
  echo "Building the client"
  (cd client && npm ci --no-audit --no-fund --silent && npm run build --silent)
fi

echo "Sending the code"
git archive HEAD | ssh "$target" "mkdir -p $APP_DIR && tar -x -C $APP_DIR"
if [ -d client/dist ]; then
  echo "Sending the client build"
  tar -C client -c dist | ssh "$target" "rm -rf $APP_DIR/client/dist && mkdir -p $APP_DIR/client && tar -x -C $APP_DIR/client"
fi
printf '%s @ %s\ndeployed %s\n' "$branch" "$commit" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  | ssh "$target" "cat > $APP_DIR/DEPLOYED.txt && chown -R mh3:mh3 $APP_DIR"

ssh "$target" bash -s <<REMOTE
set -euo pipefail
if ! systemctl cat mh3-webapp >/dev/null 2>&1; then
  echo "Code copied. The service mh3-webapp does not exist yet: run  WEBAPP=1 bash setup.sh  on the server."
  exit 0
fi
systemctl restart mh3-webapp
sleep 3
curl -fsS http://127.0.0.1:$PORT/api/health && echo " (web app is up)"
REMOTE
