#!/bin/bash
# Follows the page "On a lab computer" word by word on a throw-away Linux computer with Docker, and checks what it promises:
#   bash shared/app/server/try.sh
# Made for a GitHub runner. It wants the ports 8321, 8400, 9000 and 9321, writes to /etc and /opt, and adds a Linux user and an SSH key.
set -euo pipefail
cd "$(dirname "$0")"
PAGE=../mask_inbox/docs/on-a-lab-computer.md SAMPLE=$(cd ../mask_inbox/sample && pwd) HERE_=http://localhost:8321 CURL=curlimages/curl:8.17.0 FAILED=0 IMAGES=(img_0022 img_0096 img_0147 img_0159 img_0004 img_0007)
[ ! -e data ] && [ ! -e .env ] || { echo "There is one here already."; exit 1; }
say() { echo; echo "== $(date +%T) $*"; }
die() { echo "FAILED: $*"; FAILED=1; docker compose logs --tail 8 2>&1 | cut -c1-300 || true; }  # it goes on, so one try tells as much as it can
block() { awk -v w="$1" '/^```sh$/ { b = ""; on = 1; next } /^```$/ { if (on && index(b, w)) { printf "%s", b; exit } on = 0 } on { b = b $0 "\n" }' "$PAGE"; }
page() { local b; b=$(block "$1"); [ -n "$b" ] || { die "the page has no block with $1"; return; }; echo "$b" | sed 's/^/   $ /'; eval "$b"; }
is() { if [ "$1" = "$2" ]; then echo "ok  $3"; else die "$3: got $1, not $2"; fi; }
has() { if [[ $1 == *"$2"* ]]; then echo "ok  $3"; else die "$3: $1"; fi; }
code() { curl -s --max-time 5 -o /dev/null -w '%{http_code}' "$@" || true; }
state() { curl -s "$HERE_/api/state" | jq -r "$1"; }
until_() { local i; for i in $(seq 180); do [ "$(eval "$1" 2>/dev/null)" = "$2" ] && return; sleep 1; done; die "never came: $1 = $2, last: $(eval "$1" 2>&1 | tail -3)"; }
set_() { sed -i "/^#\?$1=/d" .env; echo "$1=$2" >> .env; }
files() { for x in image=images model_1=masks/model_1 model_2=masks/model_2 model_3=masks/model_3; do echo "-F ${x%%=*}=@$1/${x#*=}/$2.tif"; done; }
decide() { state '.cases[] | select(.id == "'"$1"'") | {lines: [{kind: "decision", case: .id, files, judge, outcome: "accept", mask: 1}]}' | curl -s -H 'Content-Type: application/json' -d @- $HERE_/api/say; }
decided() { state '[.cases[] | select(.said.outcome)] | length'; }

say "Install"
has "$(docker compose config 2>&1 || true)" "what is in the images" "no settings"
page "cp example.env"; set_ GROUNDED_USER "$(id -u):$(id -g)"; set_ GROUNDED_WORKERS 1; set_ GROUNDED_MEMORY 2g
rmdir data; has "$(docker compose up -d 2>&1 || true)" "does not exist" "a missing folder"; docker compose down 2> /dev/null; mkdir data
SECONDS=0; page "docker compose up -d"; until_ 'docker inspect -f "{{.State.Health.Status}}" grounded-grounded-1' healthy; echo "healthy after $SECONDS s"
docker image ls grounded; is "$(docker compose exec grounded id -u)" "$(id -u)" "not root"; is "$(docker run --rm --entrypoint id grounded -u)" 1000 "not root by itself"

say "Who can open the page"
is "$(code $HERE_/)$(code $HERE_/llms.txt)" 200200 "this computer"; me=$(hostname -I | cut -d' ' -f1)
is "$(code "http://$me:8321/")$(code "http://$me:8400/cases")" 000000 "nobody by the network address $me"
is "$(code -H 'Host: evil.example' $HERE_/api/state)$(code -H 'Origin: http://evil.example' $HERE_/api/state)" 403403 "another website"
mkdir -p ~/.ssh; ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/try; cat ~/.ssh/try.pub >> ~/.ssh/authorized_keys; chmod 700 ~/.ssh; chmod 600 ~/.ssh/authorized_keys; chmod go-w ~; sudo systemctl start ssh
ssh -N -L 9321:localhost:8321 -i ~/.ssh/try -o StrictHostKeyChecking=no "$USER@localhost" & TUNNEL=$!
until_ 'code http://localhost:9321/' 200; is "$(code -H 'Origin: http://localhost:9321' http://localhost:9321/api/state)" 200 "through SSH, on another port"; kill $TUNNEL

say "Images: from this computer, from the folder, from another computer"
has "$(curl -s $HERE_/cases -F case=here $(files "$SAMPLE" img_0022))" '"judging":true' "sent from here"
mkdir -p data/masks/model_{1,2,3}; cp "$SAMPLE/images/img_0096.tif" data/images/; for m in 1 2 3; do cp "$SAMPLE/masks/model_$m/img_0096.tif" data/masks/model_$m/; done; until_ "state .run.done" 2; echo "ok  saved in the folder"
set_ GROUNDED_PASSWORD "a long password"; SECRET=whsec_$(openssl rand -base64 32); echo "$SECRET" > /tmp/secret.txt; set_ GROUNDED_WEBHOOK_SECRET "$SECRET"; set_ GROUNDED_NOTIFY http://host.docker.internal:9000/decisions
awk '/^```python receiver.py$/ { on = 1; next } /^```$/ { on = 0 } on' ../mask_inbox/docs/receiving-decisions.md | sed 's/"127.0.0.1"/"0.0.0.0"/' > /tmp/receiver.py; (cd /tmp && python3 receiver.py > receiver.log 2>&1) & RECEIVER=$!
page "docker compose up -d"; until_ 'code $HERE_/healthz' 200; is "$(code "http://$me:8321/")" 000 "the page is still only for this computer"
far() { docker run --rm -v "$SAMPLE:/s:ro" $CURL -s "http://$me:8400/cases" -H "Authorization: Bearer $1" -F case=far $(files /s img_0147); }
has "$(far wrong)" password "a wrong password"; sleep 1; has "$(far "a long password")" '"judging":true' "sent from another container"
until_ "state .run.done" 3; is "$(code -H 'Authorization: Bearer a long password' "http://$me:8400/api/state")" 404 "the second address shows no page"
until_ 'grep -c "^far " /tmp/receiver.log' 1; echo "ok  told: $(grep '^far' /tmp/receiver.log)"; docker compose exec grounded env | grep -c PASSWORD | sed 's/^/the password is in the settings of the container: /'

say "Stop in the middle of a run"
has "$(decide far)" '"ok":true' "a decision"
for i in $(seq 30); do curl -s -o /dev/null --max-time 5 --retry 20 --retry-delay 1 --retry-all-errors $HERE_/cases -F case=r$i $(files "$SAMPLE" ${IMAGES[$((i % 6))]}) & (( i % 8 )) || wait $(jobs -p | tail -8); done; sleep .2
before=$(state .run.done); SECONDS=0; docker compose stop 2> /dev/null; took=$SECONDS
echo "stopped at $before of 33, in $took s"; [ "$before" -lt 33 ] || die "it was done before the stop"; is "$(docker inspect -f '{{.State.ExitCode}}' grounded-grounded-1)" 0 "a clean stop"; docker compose logs --tail 2
docker compose start 2> /dev/null; wait $(jobs -p | grep -v "^$RECEIVER$") || true; until_ "state .run.done" 33; is "$(state '[.cases[] | select(.status == "done")] | length')" 33 "all judged after it"; echo "seconds an image, one at a time: $(state "[.cases[].seconds] | sort | [first, .[length / 2 | floor], last] | tostring")"
for i in 1 2 3; do decide r$i > /dev/null; done; docker compose kill -s KILL 2> /dev/null; docker compose start 2> /dev/null; until_ "state .run.done" 33; is "$(decided)" 4 "nothing decided is lost by a kill"
has "$(docker compose run --rm grounded 2>&1 || true)" "Another run" "a second one on the same folder"

say "Delete the container"
kept() { decided; curl -s $HERE_/api/lab | jq -c '[.to, .secret]'; sha256sum data/results/answers.jsonl data/.config/grounded/* | cut -c1-12; grep PASSWORD .env; }
sed -i '/^GROUNDED_NOTIFY=\|^GROUNDED_WEBHOOK_SECRET=/d' .env; docker compose up -d 2> /dev/null; until_ "state .run.done" 33  # now the address comes from the page, and the tool makes the secret
curl -s -H 'Content-Type: application/json' -d '{"address": "http://host.docker.internal:9000/mine"}' $HERE_/api/address > /dev/null; signing=$(curl -s -H 'Content-Type: application/json' -d '{}' $HERE_/api/secret | jq -r .secret); [[ $signing == whsec_* ]] || die "no signing secret: $signing"; sleep 2
was=$(kept); echo "$was" | sed 's/PASSWORD=.*/PASSWORD=(hidden)/'
docker compose down 2> /dev/null; is "$(docker ps -aq --filter name=grounded | wc -l | tr -d ' ')" 0 "the container is gone"; docker compose up -d 2> /dev/null; until_ "state .run.done" 33; is "$(kept)" "$was" "everything is there after docker compose down"
docker rm -f grounded-grounded-1 > /dev/null; docker image rm -f grounded > /dev/null; docker compose up -d > /dev/null 2>&1; until_ "state .run.done" 33; is "$(kept)" "$was" "everything is there after docker rm -f, with a new image"
has "$(far "a long password")" '"judging":true' "the same password"; grep -q "$signing" data/.config/grounded/* && echo "ok  the same signing secret"
has "$(docker run --rm -e GROUNDED_OBJECT=lamella grounded 2>&1 || true)" "Not started, as everything would be lost" "docker run without a folder"
docker run -d --name named -e GROUNDED_OBJECT=lamella -v grounded-try:/data grounded > /dev/null; until_ 'docker inspect -f "{{.State.Health.Status}}" named' healthy; echo "ok  a named volume will do"; docker rm -f named > /dev/null; docker volume rm grounded-try > /dev/null
docker run -d --rm --name demo grounded demo > /dev/null; until_ 'docker inspect -f "{{.State.Health.Status}}" demo' healthy; echo "ok  the demo needs no folder"; docker rm -f demo > /dev/null

say "Backup, a new version, and back"
page "tar czf"; until_ "state .run.done" 33; judged() { cat data/results/cases/*.json | sha256sum; }; was=$(judged)
echo "A new line." >> ../mask_inbox/docs/quick-start.md; sed -i '/^git pull$/d' "$PAGE"; page "--build" 2>&1 | tail -3
until_ "state .run.done" 33; has "$(curl -s $HERE_/docs/quick-start.md)" "A new line" "the new version runs"; is "$(judged)" "$was" "nothing is judged again"
decide r4 > /dev/null; is "$(decided)" 5 "one more decision"; page "tar xzf"; until_ "state .run.done" 33; is "$(decided)" 4 "back to the backup"; [ ! -e data/.config ] || ls -l data/.config/grounded; is "$(judged)" "$was" "nothing is judged again"

say "A folder it may not write in"
has "$(GROUNDED_USER=4321:4321 docker compose run --rm grounded 2>&1 || true)" "cannot be" "not its folder"
docker stats --no-stream; docker compose down 2> /dev/null; kill $RECEIVER 2> /dev/null || true

say "Without Docker"
sudo ln -sfn "$(git rev-parse --show-toplevel)" /opt/mic-hackathon; sudo cp "$(command -v uv)" "$(command -v uvx)" /usr/local/bin/ 2> /dev/null || true; chmod o+x ~ ~/work 2> /dev/null || true
page "example.env /etc"; page "systemctl enable"; until_ 'curl -s $HERE_/healthz' '{"ok":true}'
curl -s -o /dev/null $HERE_/cases -F case=here $(files "$SAMPLE" img_0022); until_ "state .run.done" 1; echo "ok  it judges"
sudo systemctl stop grounded; sudo journalctl -u grounded --no-pager | tail -6; is "$(systemctl show -p Result --value grounded)" success "a clean stop"
if [ $FAILED = 0 ]; then say "All of it works"; else say "Something failed, see above"; exit 1; fi
