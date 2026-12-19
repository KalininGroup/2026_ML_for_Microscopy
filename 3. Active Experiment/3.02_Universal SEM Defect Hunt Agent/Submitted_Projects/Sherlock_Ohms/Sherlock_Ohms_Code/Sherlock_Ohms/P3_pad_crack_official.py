"""Scored cracked pad only. Run beside hunt_pad_crack_proven.py."""
import argparse
import math
from datetime import datetime
import hunt_common as HC
import hunt_pad_crack_proven as pad
from semtwin import Client

ID = "hunt-pad-crack"


class ScoredPad(HC.SafeSession):
    def __init__(self, client, raw, log):
        self._c, self._s, self.log = client, raw, log
        self.id, self.clock, self.challenge = raw.id, raw.clock, raw.challenge
        self.writes, self.submits = 0, []
        self._verified = self.sent = self.sandbox = False
        self.verify()

    def verify(self):
        if HC._cid(self._s.challenge) != ID or not any(
                e.id == self.id and HC._cid(e.challenge) == ID for e in self._c.sessions()):
            raise HC.SafetyError("Cannot verify official cracked pad session")
        self._verified = True
        return True

    def submit(self, *, x, y):
        if self.sent or not all(map(math.isfinite, (x, y))):
            raise HC.SafetyError("Repeated or invalid answer refused")
        self.verify()
        run = self.state().get("run") or {}
        self.log.summary["before_submission"] = run
        self.log(f"Server before submission {run}")
        if run.get("attempts_used") != 0 or run.get("actions_used", 150) >= 150 or run.get("time_used", 600) >= 600:
            raise HC.Stop("Cannot confirm remaining official budget")
        self.sent = True
        self.writes += 1
        self.log(f"Official submission x={x} y={y} metres. Do not retry.")
        # Send directly through the SDK without the patient client's busy retries.
        result = Client.request(self._c, "POST", self._s.base + "/submit",
                                json={"answer": {"x": x, "y": y}}).json()
        self.submits.append(result)
        self.log.summary["verdict"] = result
        return result


class OfficialLog(HC.RunLog):
    def __call__(self, message="", *a, **kw):
        super().__call__(str(message).replace("PRACTICE answer sent", "OFFICIAL answer sent"), *a, **kw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit-official", action="store_true", required=True)
    parser.add_argument("--debug-frames", action="store_true")
    args = parser.parse_args()
    client = HC.client_from_env()
    entry = next((e for e in client.challenges() if e.get("id") == ID), {})
    print(ID, entry.get("status"), entry.get("budget"))
    if entry.get("status") != "available" or entry.get("attempts_left") != 1 or entry.get("session"):
        raise SystemExit("Only a fresh available official run is supported. Check your dashboard.")
    if input("One scored attempt, no restart. Type hunt-pad-crack to start: ").strip() != ID:
        raise SystemExit("Cancelled before start.")
    pad.BUDGET.update(time=600., actions=150, answers=1)
    log = OfficialLog("official_pad_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    log.summary.update(mode="official", challenge=ID)
    sess = None
    try:
        sess = ScoredPad(client, client.start(ID), log)
        scope = HC.Scope(sess, log)
        pad.PadCrack(sess, scope, log, submit=True, debug_frames=args.debug_frames).run()
        if not sess.sent:
            log("No answer sent. Check the log and dashboard.")
    except HC.Stop as exc:
        log.summary["stopped"] = str(exc)
        log(f"Stopped. {exc}")
    finally:
        if sess is not None:
            log.summary.update(writes=sess.writes, submission_started=sess.sent)
            if sess.sent and not sess.submits:
                print("Unknown submission outcome. Check the verdict before taking any action.")
        print("Summary", log.save())


if __name__ == "__main__":
    main()
