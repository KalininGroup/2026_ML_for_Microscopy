"""The referee: an agent may propose experiments, plain code gives the verdict, and everything proposed stays on the record."""
import hashlib
import json
import time
from pathlib import Path
from .laws import LAWS


def verdict(value, err, band):
    """BROKEN only if the whole error range lies outside the band, 'holds' only if it lies inside, otherwise 'undecided'."""
    lo, hi = band
    if value != value:
        return "could not measure"
    if value + err < lo or value - err > hi:
        return "BROKEN"
    inside = (value - err >= lo or lo == 0) and value + err <= hi      # a band that starts at 0 has no lower limit
    return "holds" if inside else "undecided"


def out_of_scope(law, settings):
    """Why an experiment is refused, or None. A law is only applied where it is known to be valid."""
    for k in settings:
        if k not in law.scope:
            return f"{law.id} has no setting {k!r}; it takes {sorted(law.scope)}"
    for k, allowed in law.scope.items():
        if k not in settings:
            return f"{law.id} needs {k}: {allowed}"
        v = settings[k]
        if isinstance(allowed, list) and v not in allowed:
            return f"{k} = {v!r} is outside the range where this law is tested: {allowed}"
        if isinstance(allowed, tuple) and not (isinstance(v, (int, float)) and allowed[0] <= v <= allowed[1]):
            return f"{k} = {v!r} is outside the range where this law is valid: {allowed[0]} to {allowed[1]}"
    return None


class Ledger:
    """An append-only log. Each line carries the hash of the line before it, so a changed or deleted line shows."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = [json.loads(x) for x in self.path.read_text().splitlines()] if self.path.exists() else []

    @staticmethod
    def _hash(row):
        return hashlib.sha256(json.dumps({k: v for k, v in row.items() if k != "hash"}, sort_keys=True).encode()).hexdigest()

    def add(self, kind, **what):
        row = dict(n=len(self.rows) + 1, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), kind=kind, **what,
                   previous=self.rows[-1]["hash"] if self.rows else "start")
        row["hash"] = self._hash(row)
        self.rows.append(row)
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def intact(self):
        prev = "start"
        for r in self.rows:
            if r["previous"] != prev or r["hash"] != self._hash(r):
                return False
            prev = r["hash"]
        return True


class Referee:
    def __init__(self, tem, ledger, budget=None):
        self.tem, self.ledger, self.budget = tem, ledger, budget

    def spent(self):
        return sum(r["kind"] == "result" for r in self.ledger.rows)

    def closed(self):
        return any(r["kind"] == "report" for r in self.ledger.rows)

    def propose(self, law_id, settings, reason):
        """Puts an experiment on the record, with the limits it will be judged by, before anything is measured."""
        if self.closed():
            return dict(refused="the final report is in; no more experiments")
        if law_id not in LAWS:
            return dict(refused=f"no such law: {law_id}; choose from {list(LAWS)}")
        law = LAWS[law_id]
        why = out_of_scope(law, settings)
        if why:
            self.ledger.add("refused", law=law_id, settings=settings, reason=reason, why=why)
            return dict(refused=why)
        row = self.ledger.add("proposal", law=law_id, settings=settings, reason=reason, quantity=law.quantity, band=list(law.band))
        return dict(proposal=row["n"], law=law.statement, will_measure=law.quantity, allowed_band=list(law.band), because=law.why_band)

    def run(self, proposal):
        p = next((r for r in self.ledger.rows if r["n"] == proposal and r["kind"] == "proposal"), None)
        if p is None:
            return dict(refused=f"no proposal number {proposal}")
        if any(r["kind"] == "result" and r["proposal"] == proposal for r in self.ledger.rows):
            return dict(refused="already run; propose it again if you want a repeat")
        if self.closed():
            return dict(refused="the final report is in; no more experiments")
        if self.budget is not None and self.spent() >= self.budget:
            return dict(refused=f"the budget of {self.budget} experiments is used up")
        law = LAWS[p["law"]]
        try:
            m = law.run(self.tem, **p["settings"])
            m = dict(value=round(float(m["value"]), 4), err=round(float(m["err"]), 4), measured=m["measured"], expected=m["expected"])
            v = verdict(m["value"], m["err"], law.band)
        except Exception as e:   # a failed measurement is a result too, and stays on the record
            m, v = dict(value=None, err=None, measured=f"{type(e).__name__}: {e}"[:200], expected=""), "could not measure"
        self.ledger.add("result", proposal=proposal, law=p["law"], settings=p["settings"], verdict=v, **m)
        return dict(law=law.statement, settings=p["settings"], measured=m["measured"], expected=m["expected"], value=m["value"], error=m["err"], allowed_band=list(law.band), verdict=v)

    def summary(self):
        """One line per law. A law counts as BROKEN only after two different experiments say so."""
        out = {}
        for law in LAWS:
            rows = [r for r in self.ledger.rows if r["kind"] == "result" and r["law"] == law]
            bad = {json.dumps(r["settings"], sort_keys=True) for r in rows if r["verdict"] == "BROKEN"}
            out[law] = ("not tested" if not rows else "BROKEN" if len(bad) >= 2 else "broken once" if bad
                        else "holds" if all(r["verdict"] == "holds" for r in rows) else "undecided")
        return out

    def standard(self, laws=None, say=lambda *_: None):
        """Runs every law's standard experiments, with no agent involved."""
        for law in laws or LAWS:
            for s in LAWS[law].panel:
                r = self.run(self.propose(law, dict(s), "standard experiment")["proposal"])
                say(f"  {r['verdict']:>17}  {law:<19} {r['value']!s:>8}  {r['measured']}  |  expected {r['expected']}")
        return self.summary()
