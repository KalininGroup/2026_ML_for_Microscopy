"""L1 Dozen rep10 with per-pose covariance propagation.

Require full support for all twelve poses. Keep the original optical fit intact.
Only the public design and the current assignment enter the uncertainty model.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import numbers
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol
from urllib.parse import urlsplit

import numpy as np


class Rejected(RuntimeError):
    """No qualified result. Never retry a frame from this code path."""


def demand(ok: bool, reason: str) -> None:
    if not ok:
        raise Rejected(reason)


def prior_sigma(key: str, nominal: Mapping[str, Any]) -> float:
    """The published L1 prior, with no implicit nominal-value substitutions."""
    if key == "z_mm":
        return 2.0
    if key == "half_width_mm":
        return .15 * nominal["half_width_mm"]
    if key == "gain":
        return .05
    if key == "gain_mT_per_unit":
        return .10 * nominal["gain_mT_per_unit"]
    if key == "rotation_deg":
        return 5.0
    raise Rejected("unexpected parameter")


def NominalModel(level: str) -> Any:
    """Purely local public model. Never receives the assigned seed or a URL."""
    demand(level == "L1", "only L1")
    demand(os.getenv("EDMORE_EMTWIN", "").lower() != "installed",
           "use the reviewed bundled emtwin dependency")
    from tem_twin3.column_oracle.identifiability import NominalModel as PublicModel
    return PublicModel(level)


# Historical blocks. Source lines are indexed in the separate private provenance ledger.

# Source four_harness.py [7–8]
L=('diffraction_lens','intermediate_lens','projector_lens_1','projector_lens_2')
D=('image_deflector_upper','image_deflector_lower')

# Source four_harness.py [15–18]
def configure(oracle):
    oracle.reset()
    oracle.set_specimen(False)
    for n in L:oracle.set_lens(n,0.)

# Source four_harness.py [22–26]
def center(m):
    f=np.array(m['image'],float)
    assert f.sum()>0
    q=np.arange(f.shape[1])-.5*(f.shape[1]-1)
    return ((f.sum(0)@q)-1j*(f.sum(1)@q))*m['pixel_size_m']/f.sum()

# Source lens_duo.py [24–27]
def design():
    first=[dict(n=n,e=1.,c3=1.,beta=5.,mini=.6,obj=1.)for n in L]
    second=[dict(n=n,e=e,c3=1.,beta=3.5)for n,e in zip(L,[.72,.70,.65,.95])]
    return first+second

# Source lens_dozen.py [4–5]
def coil_commands():
    return [dict(n=L[0],e=e,c3=1.,beta=8.,mini=1.,obj=1.,dname=dname)for dname in D for e in [0.,.55]]

# Source lens_tight.py [2–8]
def aim(o,n=None,e=0,beta=1.75,mini=0.,obj=0.,c3=1.,dname='beam_deflector_upper'):
    configure(o)
    o.set_lens('objective_lens',obj)
    o.set_lens('mini_condenser',mini)
    o.set_lens('c3_lens',c3)
    if n: o.set_lens(n,e)
    o.set_deflector(dname,beta,0.)

# Source lens_setup.py [9–12]
def obs(o,cmd):
    aim(o,**cmd)
    y,_=o.observables()
    return np.r_[1000*y[4:6],1000*np.exp(y[8])]

# Source lens_tight.py [13–20]
def collect(o,cmd,exposure=.0003):
    aim(o,**cmd)
    m=o.acquire(binning=4,exposure_s=exposure)
    f=np.array(m['image'],float)
    v=center(m)*1000
    q=(np.arange(f.shape[1])-.5*(f.shape[1]-1))*m['pixel_size_m']*1000
    rad2=((f.sum(0)+f.sum(1))@(q*q))/f.sum()-abs(v)**2
    return dict(cmd=cmd,xy_mm=[v.real,v.imag],r_mm=float(np.sqrt(rad2)),N=float(f.sum()),pix_mm=float(m['pixel_size_m'])*1e3,exposure=m['exposure_s'],edges=float((f[:1].sum()+f[-1:].sum()+f[:,:1].sum()+f[:,-1:].sum())/f.sum()))

# Source dozen_fit.py [8–69]
def model_parameters(model,n):
    keys=['z_mm','half_width_mm','gain'] if n in L else ['z_mm','gain_mT_per_unit','rotation_deg']
    base=np.array([model.base[n,k] for k in keys])
    prior=np.array([prior_sigma(k,model.public_nominal[n])for k in keys])
    def setx(x):
        model.set_params({(n,k):float(v)for k,v in zip(keys,base+prior*x)})
    return keys,base,prior,setx
def fit(model,n,records,with_radius=True,noz=False,niter=6):
    keys,base,prior,setx=model_parameters(model,n)
    cmd=[r['cmd'] for r in records]
    # RMS of a uniform disk from rim radius; square pixel rounding term.
    pix=records[0].get('pix_mm',.056)
    Y=np.array([r['xy_mm']+[r['r_mm']] for r in records])
    norm=np.linalg.norm(Y[:,:2],axis=1)
    s=.001+norm*.00045+(.003 if pix>.12 else 0.)
    sr=.0005+Y[:,2]*.0015+(.002 if pix>.12 else 0.)
    noise=np.column_stack([s,s,sr if with_radius else np.ones(len(Y))*1.e6])
    def predict(x):
        setx(x)
        y=np.array([obs(model,k) for k in cmd])
        y[:,2]=np.sqrt(y[:,2]**2/2.+pix**2/6.)
        return y
    def loss(x):
        return ((predict(x)-Y)/noise).ravel()
    x=np.zeros(3)
    a=np.ones(3)
    if noz:a[0]=1.e8
    for step in range(niter):
        err=loss(x)
        h=np.array([.1,.003,.008])
        J=np.array([(loss(x+np.eye(3)[i]*h[i])-err)/h[i]for i in range(3)]).T
        cov=np.linalg.inv(J.T@J+np.diag(a))
        update=-cov@(J.T@err+x*a)
        old=np.linalg.norm(err)
        alpha=1.
        while alpha>.13:
            z=np.clip(x+alpha*update,-2.5,2.5)
            if np.linalg.norm(loss(z))<=old:break
            alpha*=.5
        if np.linalg.norm(z-x)<.0025:
            x=z;break
        x=z
    mode=base+prior*x
    se=np.sqrt(np.diag(cov))
    val=loss(x)
    setx(np.zeros(3))
    sigma=np.maximum(se,[.1,.025,.025] if n in L else [.10,.015,.015])
    return dict(name=n,z=x.tolist(),se=se.tolist(),estimate={k:[float(v),float(u)]for k,v,u in zip(keys,mode,sigma*prior)},resid=val.tolist(),iters=step+1)
def group(records,n):
    if n in L:return [r for r in records if r['cmd'].get('n')==n and r['cmd'].get('e')>0 and r['cmd'].get('dname')not in D]
    return [r for r in records if r['cmd'].get('dname')==n]
def solve(records,model=None,mode="both"):
    t=time.time(); model=NominalModel("L1") if model is None else model; out={}
    for n in L+D:
        r=group(records,n)
        if not r: continue
        row=fit(model,n,r,with_radius=(mode!='xy' and n in L))
        out[n]=row
        model.set_params({(n,k):v[0]for k,v in row['estimate'].items()})
        print(n,round(time.time()-t,2),'x',np.round(row['z'],4),'se',np.round(row['se'],3),'resid',np.round(row['resid'],2),row['iters'],flush=True)
    model.set_params(dict(model.base))
    return out

# Adapter. The five CLI options identify one assignment. No local practice switch.
PARAMS = {**{n: ("z_mm", "half_width_mm", "gain") for n in L},
          **{n: ("z_mm", "gain_mT_per_unit", "rotation_deg") for n in D}}
ALL_LENSES = ("c1_lens","c2_lens","c3_lens","mini_condenser","objective_lens",*L)
ALL_COILS = ("gun_deflector","beam_deflector_upper","beam_deflector_lower",*D)
POSE_ROLES = (*L, *L, D[0], D[0], D[1], D[1])
REPEATS = 10
ROLES = tuple(name for name in POSE_ROLES for _ in range(REPEATS))
N_SHOTS = len(ROLES)
BIN = 4
EXPOSURE = 2e-4
PITCH = 14e-6 * BIN
COST = max(1, math.floor(EXPOSURE / 5.0)) / math.sqrt(BIN)
TIME_LIMIT = 5400.0
FIELDS = {"cmd","xy_mm","r_mm","N","pix_mm","exposure","edges"}


class Column(Protocol):
    def info(self) -> Mapping[str, Any]: ...
    def nominal(self) -> Mapping[str, Any]: ...
    def hidden_parameters(self) -> Mapping[str, list[str]]: ...
    def state(self) -> Mapping[str, Any]: ...
    def reset(self) -> Any: ...
    def set_specimen(self, inserted: bool) -> Any: ...
    def set_lens(self, name: str, excitation: float) -> Any: ...
    def set_deflector(self, name: str, x: float, y: float) -> Any: ...
    def acquire(self, *, exposure_s: float, binning: int) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class Receipt:
    index: int
    role: str
    image_sha256: str
    row_json: str
    seal: str


@dataclass(frozen=True)
class Result:
    submission: dict[str, Any]
    receipts: tuple[Receipt, ...]  # private only, never part of submitted JSON
    diagnostics: dict | None = None


def compact(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)


def finite(x: Any) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_)) and math.isfinite(x)


def near(x: Any, y: float) -> bool:
    return finite(x) and math.isclose(float(x), y, rel_tol=1e-12, abs_tol=1e-15)


def pairs() -> list[dict]:
    commands = design() + coil_commands()
    demand(len(commands) == len(POSE_ROLES) == 12, "incomplete 8+4 design")
    demand(len({compact(c) for c in commands}) == 12, "duplicate command")
    for optic, cmd in zip(POSE_ROLES, commands):
        role = cmd.get("dname", cmd["n"])
        demand(role == optic, "invalid role ordering")
    return [k for k in commands for _ in range(REPEATS)]


def check_counter(public: Mapping[str, Any], seed: int, count: int) -> None:
    demand(public.get("level") == "L1" and type(public.get("seed")) is int
           and public["seed"] == seed, "wrong assignment")
    demand(type(public.get("acquisitions")) is int and public["acquisitions"] == count,
           "image counter mismatch")
    demand(near(public.get("budget_used"), count * COST), "full cost mismatch")


def check_info(info: Mapping[str, Any], seed: int, count: int) -> float:
    check_counter(info, seed, count)
    budget = info.get("budget")
    demand(budget is None or (finite(budget) and budget >= N_SHOTS * COST),
           "insufficient budget")
    limit = info.get("time_limit_s")
    elapsed = info.get("elapsed_s", 0.0)
    demand((limit is None or (finite(limit) and limit > 0)) and finite(elapsed)
           and elapsed >= 0, "invalid timing metadata")
    remaining = min(TIME_LIMIT, TIME_LIMIT if limit is None else float(limit)) - elapsed
    demand(remaining > 0, "expired assignment")
    return remaining


def check_model(col: Column, model: Any) -> dict:
    demand(model is not col, "assigned column is not a nominal model")
    for method in ("reset","set_specimen","set_lens","set_deflector","set_params","observables"):
        demand(callable(getattr(model, method, None)), "nominal capability missing")
    schema = col.hidden_parameters()  # public parameter names only
    demand(set(schema) == set(PARAMS) and
           set(model.base) == {(n, k) for n, keys in PARAMS.items() for k in keys},
           "incompatible L1 elements")
    nominal = col.nominal()
    for n, keys in PARAMS.items():
        demand(len(schema[n]) == 3 and set(schema[n]) == set(keys), "parameter mismatch")
        for k in keys:
            demand(near(nominal[n].get(k), model.base[n,k])
                   and near(model.public_nominal[n].get(k), model.base[n,k]),
                   "public and local nominal model disagree")
            demand(prior_sigma(k, nominal[n]) > 0, "invalid prior")
    return nominal


def verify_pose(public: Mapping[str, Any], seed: int, index: int, cmd: dict) -> None:
    check_counter(public, seed, index)
    lenses = {n: (0.0 if n in L else 1.0) for n in ALL_LENSES}
    lenses.update({"objective_lens":cmd.get("obj", 0.0),
                   "mini_condenser":cmd.get("mini", 0.0), "c3_lens":cmd.get("c3", 1.0)})
    lenses[cmd["n"]] = cmd["e"]
    coils = {n: (0., 0.) for n in ALL_COILS}
    coils[cmd.get("dname", "beam_deflector_upper")] = (cmd["beta"], 0.)
    demand(public.get("specimen_in") is False and near(public.get("ht_offset_V"), 0.),
           "unexpected specimen or tension")
    observed = public.get("lens", {})
    steering = public.get("deflector", {})
    demand(set(observed) == set(lenses) and all(near(observed[n], v) for n,v in lenses.items()),
           "applied lenses differ from role")
    demand(set(steering) == set(coils) and
           all(len(steering[n]) == 2 and all(near(t, v) for t,v in zip(steering[n], pair))
               for n,pair in coils.items()), "applied coils differ from role")


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class _Empty(Exception):
    """A completed, charged empty image. No moment can be formed."""


class _OneRead:
    """Narrow view used only by the exact historical collect/aim functions."""
    def __init__(self, col: Column, seed: int, index: int, cmd: dict):
        self._col, self._seed, self._index, self._cmd = col, seed, index, cmd.copy()
        self.used = False
        self.digest = ""
        self.reset, self.set_lens = col.reset, col.set_lens
        self.set_specimen, self.set_deflector = col.set_specimen, col.set_deflector

    def acquire(self, *, binning: int, exposure_s: float) -> dict:
        demand(not self.used and binning == BIN and exposure_s == EXPOSURE, "unplanned read")
        self.used = True
        verify_pose(self._col.state(), self._seed, self._index, self._cmd)
        m = self._col.acquire(binning=binning, exposure_s=exposure_s)
        demand(near(m.get("cost"), COST) and near(m.get("budget_used"), COST*(self._index+1)),
               "incorrect cost receipt")
        demand(m.get("binning", BIN) == BIN and near(m.get("pixel_size_m"), PITCH)
               and near(m.get("exposure_s"), EXPOSURE), "incorrect frame metadata")
        f = m["image"]
        demand(type(f) is np.ndarray and f.dtype == np.dtype("<u4")
               and f.shape == (4096//BIN, 4096//BIN), "invalid image layout")
        # Snapshot before a subsequent call can reuse a transport buffer.
        frame = f.copy(order="C")
        frame.flags.writeable = False
        self.digest = sha(memoryview(frame).cast("B"))
        verify_pose(self._col.state(), self._seed, self._index+1, self._cmd)
        if not bool(frame.any()):
            raise _Empty
        return dict(image=frame, pixel_size_m=m["pixel_size_m"], exposure_s=m["exposure_s"])


def check_row(row: dict, cmd: dict) -> None:
    demand(set(row) == FIELDS and compact(row["cmd"]) == compact(cmd), "command binding mismatch")
    demand(len(row["xy_mm"]) == 2 and all(finite(v) for v in row["xy_mm"]) and
           finite(row["r_mm"]) and row["r_mm"] >= 0 and finite(row["N"]) and row["N"] > 0
           and near(row["pix_mm"], PITCH*1000) and near(row["exposure"], EXPOSURE),
           "invalid moment record")
    demand(finite(row["edges"]) and row["edges"] == 0, "historical edge guard failed")


def seal(index: int, role: str, digest: str, row_json: str) -> str:
    return sha(compact([index, role, digest, row_json]).encode())


def capture(col: Column, seed: int, deadline: float) -> tuple[Receipt, ...]:
    ordered = []
    for i, cmd in enumerate(pairs()):
        demand(time.monotonic() < deadline, "expired before read")
        view = _OneRead(col, seed, i, cmd)
        try:
            row = collect(view, cmd.copy(), exposure=EXPOSURE)
        except _Empty:
            row = {"cmd":cmd, "discard":"empty"}
        else:
            demand(finite(row["edges"]) and 0 <= row["edges"] <= 2, "invalid edge ratio")
            if row["edges"] != 0:
                row = {"cmd":cmd, "discard":"edge"}
            else:
                check_row(row, cmd)
        demand(view.used and len(view.digest) == 64, "missing image")
        payload = json.dumps(row, allow_nan=False)
        ordered.append(Receipt(i, ROLES[i], view.digest, payload, seal(i, ROLES[i], view.digest, payload)))
    return tuple(ordered)


@dataclass(frozen=True)
class Selection:
    rows: list[dict]
    pose_counts: tuple[int, ...]
    group_counts: tuple[int, ...]
    edge: int
    empty: int


class Incomplete(Rejected):
    """Complete accounting but insufficient support for the fit."""
    def __init__(self, selection: Selection):
        self.summary = dict(images=N_SHOTS, acquisitions=COST*N_SHOTS,
                            usable=len(selection.rows), empty=selection.empty, edge=selection.edge,
                            per_pose=selection.pose_counts, per_group=selection.group_counts)
        super().__init__("incomplete support, no output: " + compact(self.summary))


def bind(receipts: tuple[Receipt, ...]) -> Selection:
    demand(len(receipts) == N_SHOTS, "incomplete capture")
    rows, roles = [], []
    per_pose = [0] * len(POSE_ROLES)
    dropped = {"edge":0, "empty":0}
    for i, (ticket, cmd) in enumerate(zip(receipts, pairs())):
        demand((ticket.index, ticket.role) == (i, ROLES[i])
               and len(ticket.image_sha256) == 64 and
               ticket.seal == seal(i, ticket.role, ticket.image_sha256, ticket.row_json),
               "receipt or sequence mismatch")
        row = json.loads(ticket.row_json)
        if "discard" in row:
            demand(set(row) == {"cmd","discard"} and compact(row["cmd"]) == compact(cmd)
                   and row["discard"] in dropped, "invalid rejection")
            dropped[row["discard"]] += 1
            continue
        check_row(row, cmd)
        per_pose[i // REPEATS] += 1
        rows.append(row)
        roles.append(ticket.role)
    per_group = []
    for optic in PARAMS:
        paired = group(rows, optic)
        expected = [r for r, role in zip(rows, roles) if role == optic]
        size = sum(n for n, role in zip(per_pose, POSE_ROLES) if role == optic)
        demand(len(paired) == size and all(a is b for a,b in zip(paired, expected))
               and size == len(expected) and size <= 2*REPEATS, "wrong fit grouping")
        per_group.append(size)
    demand(sum(per_group) == len(rows) == N_SHOTS - sum(dropped.values()), "count imbalance")
    return Selection(rows, tuple(per_pose), tuple(per_group), dropped["edge"], dropped["empty"])


def per_run(raw: dict, nom: Mapping[str, Any]) -> dict:
    """Keep the Dozen block estimates and local standard deviations unchanged."""
    ids = {}
    for el, params in raw["estimates"].items():
        for q, (_, sigma) in params.items():
            demand(finite(sigma) and sigma > 0, "invalid per-run uncertainty")
            ratio = sigma / prior_sigma(q, nom[el])
            ids[f"{el}.{q}"] = "well" if ratio < 0.1 else ("coarse" if ratio < 0.5 else "not")
    demand(len(ids) == 18, "incomplete uncertainty report")
    raw["identifiability"] = ids
    return raw


def output(fitted: dict, nominal: Mapping[str, Any], *,
           seed: int, team: str, info: Mapping[str, Any], elapsed: float) -> dict:
    demand(set(fitted) == set(PARAMS), "incomplete fit")
    estimates = {}
    for n, keys in PARAMS.items():
        summary = fitted[n]
        block = summary["estimate"]
        demand(summary["name"] == n and set(block) == set(keys), "incorrect output keys")
        demand(len(summary["resid"]) == 3 * 2 * REPEATS and
               all(finite(t) for field in ("z","se","resid") for t in summary[field]),
               "wrong fit cardinality or nonfinite internal result")
        estimates[n] = {}
        for key in keys:
            value, sigma = block[key]
            demand(finite(value) and finite(sigma) and sigma != 0, "invalid estimate")
            estimates[n][key] = [float(value), float(sigma)]
    raw = dict(level="L1", seed=seed, team=team, images=info["acquisitions"],
               acquisitions=round(float(info["budget_used"]), 3),
               seconds=round(elapsed, 1), estimates=estimates)
    return per_run(raw, nominal)


# L1 detector-space uncertainty. Only the public model receives parameter changes.
def _disk_error(a, p):
    """Absolute bin-phase bias for a uniform disk, in the units of the given pitch."""
    from scipy.special import jv
    if not (a > 0 and p > 0):
        raise ValueError("positive rim and pitch required")
    k = np.arange(1., 97.)
    z = (2. * np.pi * a / p) * k
    f = np.abs(2. * jv(1, z) / z)
    df = np.abs(2. * a * jv(2, z) / z)
    # |J_n| <= 1 for integral n. Remainders use integrals of k^-2 and k^-3.
    tail = p / (np.pi * a * k[-1])
    q = min(p / 2., p / np.pi * (np.sum(f / k) + tail))
    cross = 2. * p / np.pi * (np.sum(df / k) + a * tail)
    squared = (p / np.pi)**2 * (np.sum(f / k**2) + tail / (2. * k[-1]))
    change = 2. * (cross + squared + q*q)
    r = math.sqrt(a*a/2. + p*p/6.)
    dr = max(r - math.sqrt(max(0., r*r - change)), math.sqrt(r*r + change) - r)
    return np.array([q, q, dr])


def _linearize(model, cmd, keys, prior, x, stop, lens):
    """Linearize at the same ordered state as the block fit, including zeroed commands."""
    z = x.copy()
    z[stop:] = 0.
    nobs = 3 if lens else 2
    def calculate(trial):
        model.set_params({pair: float(model.base[pair] + prior[j]*q)
                          for j, (pair, q) in enumerate(zip(keys, trial))})
        v = obs(model, cmd)
        a = v[2]
        v[2] = np.sqrt(a*a/2. + (1000.*PITCH)**2/6.)
        return v[:nobs], a
    y, a = calculate(z)
    h = .005
    J = np.empty((nobs, len(keys)))
    for j in range(len(keys)):
        u = z.copy()
        u[j] += h
        yp, _ = calculate(u)
        u[j] = z[j] - h
        ym, _ = calculate(u)
        J[:, j] = (yp - ym)/(2.*h)
    return y, a, J


def _pose_budget(reps, predicted, a, deriv, lens):
    """Means and fixed weights for the two or three fitted observables in one pose."""
    cols = 3 if lens else 2
    y = np.array([r['xy_mm'] + [r['r_mm']] for r in reps])
    pitch = 1000.*PITCH
    s = .001 + .00045*np.linalg.norm(y[:, :2], axis=1) + (.003 if pitch > .12 else 0.)
    sr = .0005 + .0015*y[:, 2] + (.002 if pitch > .12 else 0.)
    w = 1. / np.column_stack([s, s, sr])[:, :cols]**2
    W = w.sum(axis=0)
    delta = predicted - (y[:, :cols]*w).sum(axis=0)/W
    # r^2/(N-1) estimates the trace of the centroid's finite-count covariance.
    # The same scale for RMS is conservative for a resolved uniform disk.
    if any(r['N'] <= 1 for r in reps):
        raise ValueError("insufficient counts")
    shot = max(r['r_mm']**2/(r['N']-1.) for r in reps)
    vals, vec = np.linalg.eigh(np.cov(y[:, :cols], rowvar=False, ddof=1))
    sample = (vec * np.maximum(vals, shot)) @ vec.T
    return deriv, W, delta, sample * (w.T @ w), _disk_error(a, pitch)[:cols], a


def _protect(width, conventional, weak, z, unresolved):
    guard = bool(weak or unresolved or np.any(np.abs(z) >= 2.5))
    return (np.maximum(width, conventional) if guard else width.copy()), guard


def _propagate(blocks, x, ordinary):
    """Propagate prior, repeat, shot and quantization terms through ordered ridge fits."""
    n = len(x)
    B = np.eye(n)
    P = np.zeros((n, n))
    shot = np.zeros_like(P)
    common = []
    b = np.zeros(n)
    diagnostics = []
    for j, pair in enumerate(blocks):
        lo, hi = 3*j, 3*j+3
        sl = slice(lo, hi)
        J = np.vstack([p[0] for p in pair])
        W = np.concatenate([p[1] for p in pair])
        d = np.concatenate([p[2] for p in pair])
        q = np.concatenate([p[4] for p in pair])
        H = J[:, sl]
        A = H.T * W
        F = A @ H
        C = np.linalg.inv(F + np.eye(3))
        G = C @ A
        # B e = P x + measurement terms, e = block estimate minus true value.
        # Earlier fitted inputs are uncertain. Later ones were still nominal.
        B[sl, :lo] = G @ J[:, :lo]
        P[sl, sl] = -C
        P[sl, hi:] = G @ J[:, hi:]
        b[sl] = np.abs(G) @ q + np.abs(C @ (x[sl] + A @ d))
        scale = max(1., float((d * W) @ d / (REPEATS * (len(d) - 3))))
        for deriv, weight, _, shot_term, _, _ in pair:
            response = C @ deriv[:, sl].T
            shot[sl, sl] += response @ shot_term @ response.T
            # Matrix Cauchy bound for arbitrary dependence within a repeated pose.
            cov = np.zeros_like(P)
            cov[sl, sl] = REPEATS * scale * ((response * weight) @ response.T)
            common.append(cov)
        weak = float(np.linalg.eigvalsh(F)[0]/(REPEATS * scale)) <= 1.
        unresolved = min(p[5] for p in pair) < 1000.*PITCH
        diagnostics.append(dict(weak=bool(weak), unresolved=bool(unresolved),
                                variance_inflation=scale))
    T = np.linalg.solve(B, np.eye(n))
    # Independent prior coordinates in units of published widths. Bias is bounded
    # in absolute value, not divided by the number of repeated exposures.
    prior2 = np.sum((T @ P)**2, axis=1)
    shot2 = np.maximum(0., np.diag(T @ shot @ T.T))
    systematic2 = np.array([np.maximum(0., np.diag(T @ v @ T.T)) for v in common])
    bias = np.abs(T) @ b
    base = prior2 + shot2 + bias**2
    primary = np.sqrt(base + systematic2.sum(axis=0))
    stress = np.sqrt(base + np.square(np.sqrt(systematic2).sum(axis=0)))
    for j, rec in enumerate(diagnostics):
        sl = slice(3*j, 3*j+3)
        primary[sl], rec['guard'] = _protect(primary[sl], ordinary[sl], rec['weak'],
                                             x[sl], rec['unresolved'])
        stress[sl] = np.maximum(stress[sl], primary[sl])
    if not (np.all(np.isfinite(stress)) and np.all(primary > 0.) and np.all(np.isfinite(primary))):
        raise ArithmeticError("invalid propagated uncertainty")
    return primary, dict(status="analytic", blocks=diagnostics, cross_pose=stress.tolist(),
                         prior_variance=prior2.tolist(), count_variance=shot2.tolist(),
                         model_variance=systematic2.sum(axis=0).tolist(), bias=bias.tolist())


def uncertainty_poses(fitted, rows, model, deadline):
    keys = [(el,k) for el, names in PARAMS.items() for k in names]
    priors = np.array([prior_sigma(k, model.public_nominal[el]) for el,k in keys])
    ordinary = np.array([fitted[el]['estimate'][k][1] for el,k in keys])/priors
    x = np.concatenate([fitted[el]['z'] for el in PARAMS])
    pairs_by_element = []
    try:
        for j, el in enumerate(PARAMS):
            rs = group(rows, el)
            pair = []
            for start in (0, REPEATS):
                if time.monotonic() + 30. >= deadline:
                    raise TimeoutError("insufficient model time")
                reps = rs[start:start+REPEATS]
                cmd = reps[0]['cmd']
                if len(reps) != REPEATS or any(r['cmd'] != cmd for r in reps):
                    raise ValueError("pose order")
                y, a, J = _linearize(model, cmd, keys, priors, x, 3*j+3, el in L)
                pair.append(_pose_budget(reps, y, a, J, el in L))
            pairs_by_element.append(pair)
        sd, diag = _propagate(pairs_by_element, x, ordinary)
        diag['independent'] = [float(v) for el in PARAMS for v in fitted[el]['se']]
        diag['ordinary'] = ordinary.tolist()
        return {key:float(std) for key,std in zip(keys, sd*priors)}, diag
    except (ArithmeticError, ValueError, np.linalg.LinAlgError, TimeoutError, ImportError) as exc:
        return None, dict(status="conventional", reason=type(exc).__name__)
    finally:
        model.set_params(dict(model.base))


def run_l1(col: Column, model: Any, *, seed: int, team: str) -> Result:
    """One assigned client and one independent offline nominal model."""
    demand(type(seed) is int and seed >= 0 and type(team) is str and bool(team.strip()),
           "invalid assignment")
    start = time.monotonic()
    deadline = start + check_info(col.info(), seed, 0)
    check_model(col, model)
    tickets = capture(col, seed, deadline)
    selection = bind(tickets)
    if len(selection.rows) != N_SHOTS:
        check_info(col.info(), seed, N_SHOTS)
        raise Incomplete(selection)
    rows = selection.rows
    demand(time.monotonic() < deadline, "expired before inversion")
    # Historical code prints per-block fit diagnostics. Keep them out of stdout.
    with contextlib.redirect_stdout(io.StringIO()):
        fitted = solve(rows, model=model, mode="both")
    widths, diagnostics = uncertainty_poses(fitted, rows, model, deadline)
    final = col.info()
    check_info(final, seed, N_SHOTS)
    end = time.monotonic()
    demand(end < deadline, "time budget exhausted")
    submission = output(fitted, model.public_nominal, seed=seed, team=team, info=final, elapsed=end-start)
    if widths is not None:
        for (element, key), width in widths.items():
            submission["estimates"][element][key][1] = width
        submission = per_run(submission, model.public_nominal)
    else:
        print("L1 conventional widths", diagnostics["reason"], flush=True)
    demand(time.monotonic() < deadline, "expired before writing")
    return Result(submission, tickets, diagnostics)


def local_address(url: str) -> tuple[str, int]:
    u = urlsplit(url)
    demand(u.scheme == "http" and u.hostname == "127.0.0.1" and u.port is not None
           and u.port > 0 and u.netloc == f"127.0.0.1:{u.port}"
           and u.path in ("", "/") and not u.query and not u.fragment,
           "requires the explicitly assigned loopback URL")
    return u.hostname, u.port


def official_bindings(url: str) -> tuple[Column, Any]:
    """Lazy official package imports. No sys.path search or practice fallback."""
    host, port = local_address(url)
    model = NominalModel("L1")
    from tem_twin3.column_oracle.client import ColumnClient
    return ColumnClient(host, port), model


def main(argv: list[str] | None = None, *,
         bindings: Callable[[str], tuple[Column, Any]] = official_bindings,
         publish: Callable[[Path, dict], None] | None = None) -> Result:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--level", required=True, choices=("L1",))
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--team", required=True)
    args = ap.parse_args(argv)
    local_address(args.url)
    demand(args.seed >= 0 and bool(args.team.strip()), "invalid assignment")
    if publish is None:
        demand(args.out.parent.is_dir() and not os.path.lexists(args.out), "fresh output path required")
    col, model = bindings(args.url)
    result = run_l1(col, model, seed=args.seed, team=args.team)
    if publish is not None:
        publish(args.out, result.submission)
    else:
        # Portable standalone sink. The owner's separate writer can be injected.
        encoded = json.dumps(result.submission, allow_nan=False, ensure_ascii=False, indent=1)
        with args.out.open("x", encoding="utf-8") as target:
            target.write(encoded + "\n")
    return result


if __name__ == "__main__":
    main()
