# Virtual SEM twin (INL / Bracara Photonics), REST API at /v1
# their python client (semtwin) lives in a repo that isn't public yet, so this is a thin stand-in.
# needs a key from POST /v1/register, which needs an invite (expected at the event).
# key goes in $env:VSEM_KEY, never in a file here
import os, io
import httpx
import numpy as np
from PIL import Image

URL = "https://virtual-sem-hackathon.bracara-photonics.com"


def info():
    return httpx.get(URL + "/v1/info").json()


def register(team, operator, invite=None, team_code=None, kind="agent"):
    # prints nothing back except the response: the key is only shown once, so save it yourself
    body = {"team": team, "operator": operator, "kind": kind}
    if invite:
        body["invite"] = invite
    if team_code:
        body["team_code"] = team_code
    r = httpx.post(URL + "/v1/register", json=body)
    r.raise_for_status()
    return r.json()


class Client:
    def __init__(self, key=None):
        self.h = httpx.Client(base_url=URL + "/v1", timeout=90,
                              headers={"X-API-Key": key or os.environ["VSEM_KEY"]})

    def get(self, path, **params):
        r = self.h.get(path, params=params)
        r.raise_for_status()
        return r.json()

    def post(self, path, body=None):
        r = self.h.post(path, json=body or {})
        r.raise_for_status()
        return r.json() if r.content else None

    def me(self):
        return self.get("/me")

    def challenges(self):
        return self.get("/challenges")

    def challenge(self, cid):
        return self.get(f"/challenges/{cid}")

    def start(self, cid):
        return Session(self, self.post(f"/challenges/{cid}/start")["id"])

    def sandbox(self, specimen="mems", seed=None):
        body = {"specimen": specimen}
        if seed:
            body["seed"] = seed
        return Session(self, self.post("/sessions", body)["id"])

    def scores(self):
        return self.get("/scores/me")


class Session:
    def __init__(self, c, sid):
        self.c, self.sid = c, sid
        self.p = f"/sessions/{sid}"

    def schema(self):
        return self.c.get(self.p + "/schema")

    def readouts(self):
        return self.c.get(self.p + "/readouts")

    def state(self):
        return self.c.get(self.p + "/state")

    def set(self, **values):
        return self.c.post(self.p + "/controls", {"values": values})

    def act(self, name):
        return self.c.post(self.p + "/actions", {"name": name})

    def wait(self, seconds):
        return self.c.post(self.p + "/wait", {"seconds": seconds})

    def image(self):
        r = self.c.h.get(self.p + "/image")
        r.raise_for_status()
        return np.array(Image.open(io.BytesIO(r.content)))  # (768, 1024) uint16

    def acquire(self):
        # scan one full frame first, otherwise the image is partly the old frame
        ro = self.readouts()
        self.wait(ro["frameTime"] + 0.05)
        return self.image(), self.readouts()

    def center_on(self, u, v):
        # stage moves the specimen: pixel (u, v) to the middle of the 1024x768 frame
        ro = self.readouts()
        px = ro["pixel"]
        return self.set(stageX=ro["stage"]["x"] - (u - 512) * px, stageY=ro["stage"]["y"] - (v - 384) * px)

    def submit(self, **answer):
        return self.c.post(self.p + "/submit", {"answer": answer})

    def give_up(self):
        return self.c.post(self.p + "/give-up")

    def close(self):
        self.c.h.delete(self.p)


if __name__ == "__main__":
    i = info()
    print(i["name"], i["version"], "| registration:", i["registration"], "| sandbox:", i["sandbox"])
    print("competitions:", [c["slug"] for c in i["competitions"]])
    if os.environ.get("VSEM_KEY"):
        c = Client()
        print(c.me())
        print([(ch["id"], ch.get("status")) for ch in c.challenges()])
