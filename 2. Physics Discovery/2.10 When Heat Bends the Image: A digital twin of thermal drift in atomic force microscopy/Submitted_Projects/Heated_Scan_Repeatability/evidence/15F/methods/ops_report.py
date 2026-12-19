"""Evaluator only. Never import this module into the marker decision rule."""
import numpy as np
from scipy.special import betaincinv
import forecast13 as f
import guard as g


FAMILIES = ("harsh_late","transfer_early")
HZ = 3600./f.PRICE_S
MET = f.METRICS.index
ARM = f.ARMS.index


def upper95(k,n):
    return 1. if k==n else float(betaincinv(k+1,n-k,.95))


def _iv(v):
    return [float(x) for x in np.quantile(v,[.025,.975])]


def _blocks(family):
    return [("all",np.ones(len(family),bool))]+[(name,family==j) for j,name in enumerate(FAMILIES)]


def _verify(p,d,t,c):
    n,l = p["n"],len(p["laws"])
    assert d["xyz"].shape == (n,2,l,2,len(f.ARMS),21,3)
    assert np.array_equal(t["family"],np.arange(n)%2)
    assert np.all((t["onset"]>=96)&(t["onset"]<=232))
    assert np.array_equal(c["release"][:,0,0],np.where(c["ann"]==144,163,179))
    assert np.array_equal(c["seams"][:,0,0],np.where(c["ann"]==144,49,62))
    assert (c["seams"][:,1,0]==62).all() and (c["seams"][:,:,1]==108).all()
    assert (c["release"][:,1,0]==179).all() and (c["release"][:,:,1]==241).all()
    assert np.all(d["rate_mask"] & ~d["visit_mask"] == 0)
    assert (d["visit_mask"][:,:,:,0] <= 3).all() and (d["visit_mask"][:,:,:,1] <= 7).all()
    thresholds = np.asarray(p["thresholds"])[None,:,None,None]
    passed = d["scores"] > thresholds
    for q in (0,1):
        history = passed[...,:q+1]
        first = np.where(history.any(-1),history.argmax(-1)+1,0)
        expected = np.where(d["alarm_valid"][...,:q+1].all(-1),first,-1)
        assert np.array_equal(d["first_crossing"][...,q],expected)
        for name,terminal,initial in (("alarm","terminal","always_rate"),
                                     ("quarantine","terminal_quarantine","always_rate"),
                                     ("alert_integrated","terminal_integrated","model_average")):
            a,b = ARM(terminal),ARM(name if q else initial)
            for field in ("xyz","valid","flags","visit_mask","rate_mask"):
                assert np.array_equal(d[field][:,:,:,q,a],d[field][:,:,:,q,b]),(q,name,field)
    same = c["ann"]!=144
    assert np.allclose(d["scores"][same,0],d["scores"][same,1],atol=1.e-9,rtol=0)
    for name in ("integrated","uncoupled","broad_z","xy_only"):
        a = ARM(name)
        take = d["valid"][same,0,:,:,a] & d["valid"][same,1,:,:,a]
        assert np.allclose(d["xyz"][same,0,:,:,a][take],d["xyz"][same,1,:,:,a][take],
                           atol=1.e-8,rtol=0)
    # Input changes after a query cannot change its already issued forecast.
    # Runtime failures remain scored even if equal inputs finish at different speeds.
    for k in range(3,l):
        ref = p["laws"].index(p["matched_negative"][k])
        before = c["release"] < t["first"][:,:,k,None]
        assert np.allclose(d["scores"][:,:,k][before],d["scores"][:,:,ref][before],
                           atol=1.e-9,rtol=0)
        ok = before[...,None] & d["valid"][:,:,k] & d["valid"][:,:,ref]
        assert np.allclose(d["xyz"][:,:,k][ok],d["xyz"][:,:,ref][ok],atol=1.e-8,rtol=0)


def _grade(p,d,t,live):
    shape = d["valid"].shape
    result = np.empty((*shape,len(f.METRICS)),float)
    for i in range(p["n"]):
        if not i%8:
            live()
        for j,k,q in np.ndindex(2,len(p["laws"]),2):
            key = (i,j,k,q)
            pred = f.Prediction(q,*(d[a][key] for a in
                ("xyz","valid","elapsed","flags","visit_mask","rate_mask","first_crossing")))
            result[key] = f.grade(q,pred,t["clock"],t["trajectory"][i])
    assert np.isfinite(result).all()
    return result


def _distortion(p,d,joint):
    # Same stage and instrument noise, with and without the marker fault.
    # At fixed lateral sampling the negative change in the Z command is
    # the additive height artifact induced solely by the changed marker.
    refs = [p["laws"].index(k) for k in p["matched_negative"]]
    pair = d["valid"] & np.take(d["valid"],refs,axis=2)
    rms,mean = (np.full(pair.shape,-1.) for _ in range(2))
    for q in (0,1):
        offset = f._window(q)[2]
        weight = np.bincount(offset,minlength=21).astype(float)/len(offset)
        z = d["xyz"][:,:,:,q,:,:,2]
        dif = z - np.take(z,refs,axis=2)
        valid = pair[:,:,:,q]
        rms[:,:,:,q] = np.where(valid,np.sqrt((dif*dif)@weight),-1.)
        mean[:,:,:,q] = np.where(valid,dif@weight,-1.)
    preserved = pair & (rms <= .20)
    both = preserved & joint & np.take(joint,refs,axis=2)
    return dict(pair_valid=pair,delta_z_rms=rms,delta_z_mean=mean,
                preserved=preserved,paired_pass=both)


def _alarms(p,d,t,c):
    seen = d["first_crossing"][...,-1] > 0
    later = d["first_crossing"][...,-1] == 2
    issue = np.where(later,c["release"][:,:,1,None],c["release"][:,:,0,None])+.1
    bad = (~d["alarm_valid"] | (d["alarm_s"]>f.DEADLINE)).any(-1)
    ready = seen & ~bad & (issue >= t["first"]) & (issue <= t["onset"][:,None,None]+84.)
    reports = []
    for tag,mask in _blocks(t["family"]):
        n = int(mask.sum())
        for j,clock in enumerate(p["clocks"]):
            for k,law in enumerate(p["laws"]):
                ix = (mask,j,k)
                false = int((seen[ix]|bad[ix]).sum()) if k<3 else 0
                reports.append(dict(family=tag,clock=clock,law=law,n=n,
                    triggered=int(seen[ix].sum()),invalid=int(bad[ix].sum()),
                    false=false if k<3 else None,upper95=upper95(false,n) if k<3 else None,
                    ready=int(ready[ix].sum()) if k>=3 else None,
                    premature=int((seen[ix]&(issue[ix]<t["first"][ix])).sum()) if k>=3 else None))
    return reports


def _rates(p,t,c,G,joint,proxy):
    tables,distortion = [],[]
    for family,mask in _blocks(t["family"]):
        for j,clock in enumerate(p["clocks"]):
            for k,law in enumerate(p["laws"]):
                active = c["release"][mask,j] >= t["first"][mask,j,k,None]
                for r,arm in enumerate(f.ARMS):
                    ix = (mask,j,k,slice(None),r)
                    block = G[ix]
                    ok = joint[ix]
                    valid = block[...,MET("valid")].astype(bool)
                    z = block[...,MET("z_rms")][valid]
                    xyz = block[...,MET("xyz_rms")][valid]
                    head = dict(family=family,clock=clock,law=law,arm=arm)
                    tables.append(dict(**head,holders=len(ok),windows=ok.size,
                        valid=int(valid.sum()),joint=int(ok.sum()),both=int(ok.all(1).sum()),
                        row65=int(ok[:,0].sum()),row111=int(ok[:,1].sum()),
                        windows_h=float(ok.sum(1).mean()*HZ),
                        z_pass=int(block[...,MET("z_pass")].sum()),
                        xyz_pass=int(block[...,MET("xyz_pass")].sum()),
                        z_at_020=int((z<=.20).sum()),z_at_050=int((z<=.50).sum()),
                        z_rms_mean=float(z.mean()) if z.size else None,
                        z_rms_p95=float(np.quantile(z,.95)) if z.size else None,
                        xyz_rms_mean=float(xyz.mean()) if xyz.size else None,
                        z_capped=float(block[...,MET("z_capped")].mean()),
                        xyz_capped=float(block[...,MET("xyz_capped")].mean()),
                        peak_s=float(block[...,MET("elapsed")].max())))
                    if k < 3:
                        continue
                    enough = active & proxy["pair_valid"][ix]
                    delta = proxy["delta_z_rms"][ix][enough]
                    delta_mean = proxy["delta_z_mean"][ix][enough]
                    good,allgood = proxy["preserved"][ix],proxy["paired_pass"][ix]
                    distortion.append(dict(**head,matched=p["matched_negative"][k],
                        windows=ok.size,kept=int(good.sum()),both_usable_kept=int(allgood.sum()),
                        affected=int(active.sum()),affected_valid=int(enough.sum()),
                        affected_kept=int(good[active].sum()),
                        affected_both_usable_kept=int(allgood[active].sum()),
                        affected_delta_z_mean_rms=float(delta.mean()) if delta.size else None,
                        affected_delta_z_p95=float(np.quantile(delta,.95)) if delta.size else None,
                        affected_mean_abs_bias=float(abs(delta_mean).mean()) if delta.size else None))
    return tables,distortion


def weights(p,family):
    # One row per bootstrap draw. Every law, decision, arm and clock retains
    # exactly the same holder multiplicity. Keep family sizes fixed.
    rng = np.random.default_rng(p["bseed"])
    w = np.zeros((p["resamples"],len(family)))
    for j in (0,1):
        sel = family==j
        n = int(sel.sum())
        w[:,sel] = rng.multinomial(n,np.full(n,1/n),size=len(w))
    return w


def _groups(names):
    """No version of the integrated candidate is a pooled comparator."""
    old = [i for i,n in enumerate(names) if n.split("/")[1] in f.ORIGINAL]
    broader = old + [i for i,n in enumerate(names) if n.split("/")[1]
                     in ("broad_z","uncoupled","xy_only")]
    fixed = lambda group: [i for i in group if names[i].startswith("fixed/")]
    assert len(set(old))==24 and len(set(broader))==30
    groups = dict(all_original=old, fixed_original=fixed(old),
                  strongest_fixed=fixed(broader), strongest_all=broader)
    for method in ("model_average","always_rate","positions","slip_model",
                   "uncoupled","broad_z","xy_only","quarantine"):
        groups[method] = [names.index("fixed/"+method)]
    assert [len(groups[x]) for x in ("fixed_original","strongest_fixed")]==[12,15]
    assert all(names[i].split("/")[1] not in
               ("integrated","alert_integrated","terminal_integrated")
               for ids in groups.values() for i in ids)
    return groups


def _compare(p,t,c,joint,w,live):
    # Arrange each holder as (law, question, complete clock/controller policy).
    n = len(t["family"])
    a = joint.transpose(0,2,3,1,4).reshape(n,len(p["laws"]),2,-1)
    names = [clock+"/"+arm for clock in p["clocks"] for arm in f.ARMS]
    who = names.index(p["nominee"])
    alert = names.index("fixed/alert_integrated")
    order = np.arange(len(names))
    pooled = _groups(names)
    groups = dict(pooled,conditional_clock=[names.index("conditional/integrated")])
    advisory_groups = dict(pooled,always_integrated=[who],
                           deferred=[names.index("fixed/terminal_integrated")])
    assert not any(who in ids for ids in groups.values())
    assert not any(alert in ids for ids in advisory_groups.values())
    assert w.ndim==2 and w.shape[1]==n and (w>=0).all()
    for family in (0,1):
        sel=t["family"]==family
        assert np.all(w[:,sel].sum(axis=1)==sel.sum())
    scores = a.sum(2).astype(float)*HZ
    pools = {name:scores[:,k] for k,name in enumerate(p["laws"])}
    def mixture(laws):
        return np.mean([pools[x] for x in laws],axis=0)
    pools["quiet"] = mixture(p["laws"][:3])
    pools["full_speed"] = mixture(p["full_speed"])
    pools["half_speed"] = mixture(p["half_speed"])
    base = mixture(("clean","quiet_lag"))
    for percentage in (1,5,10,25,50):
        r = percentage/100
        pools["prevalence_"+str(percentage)] = base*(1-r) + pools["full_speed"]*r
    summaries,pairs,diagnostics,advisory = [],[],[],[]
    for tag,mask in _blocks(t["family"]):
        count = int(mask.sum())
        boot = w[:,mask]/count
        for panel,v in pools.items():
            live()
            if tag != "all" and panel.startswith("prevalence_"):
                continue
            values = v[mask]
            point = values.mean(0)
            estimates = boot@values
            for policy,selection,destination in ((who,groups,summaries),(alert,advisory_groups,advisory)):
                for group,ids in selection.items():
                    best = np.max(point[ids])
                    rival = "|".join(names[i] for i in ids if abs(point[i]-best)<1.e-10)
                    lo,hi = _iv(estimates[:,policy]-estimates[:,ids].max(1))
                    destination.append(dict(family=tag,panel=panel,group=group,n=count,
                        candidate=names[policy],candidate_h=float(point[policy]),best_h=float(best),rival=rival,
                        gain_h=float(point[policy]-best),lo95=lo,hi95=hi))
            if panel not in p["laws"]:
                continue
            k = p["laws"].index(panel)
            ours = a[mask,k,:,who]
            for other in order[order!=who]:
                theirs = a[mask,k,:,other]
                wins,loss = ours&~theirs,~ours&theirs
                lo,hi = _iv(estimates[:,who]-estimates[:,other])
                pairs.append(dict(family=tag,panel=panel,against=names[other],
                    windows=ours.size,wins=int(wins.sum()),losses=int(loss.sum()),
                    row65_wins=int(wins[:,0].sum()),row65_losses=int(loss[:,0].sum()),
                    row111_wins=int(wins[:,1].sum()),row111_losses=int(loss[:,1].sum()),
                    gain_h=float(point[who]-point[other]),lo95=lo,hi95=hi))
    for announced in (True,False):
        choose = (c["ann"]==144)==announced
        if not choose.any():
            continue
        for panel in (*p["laws"],"full_speed","half_speed","quiet"):
            for arm in ("always_rate","positions","model_average","alarm","quarantine",
                        "broad_z","xy_only","uncoupled","integrated","alert_integrated"):
                x,y = [pools[panel][choose,names.index(prefix+"/"+arm)] for prefix in p["clocks"]]
                diagnostics.append(dict(announcement="144" if announced else "other",
                    panel=panel,arm=arm,n=len(x),conditional_h=float(x.mean()),
                    fixed_h=float(y.mean()),gain_h=float((x-y).mean())))
    return summaries,pairs,diagnostics,advisory


def _quiet_safety(p,t,G,joint):
    """Count any newly lost good window per holder, even if the other improved."""
    rows = []
    j = p["clocks"].index("fixed")
    for family,mask in _blocks(t["family"]):
        n = int(mask.sum())
        for k,law in enumerate(p["laws"][:3]):
            for method in ("integrated","alert_integrated"):
                key = (mask,j,k,slice(None),ARM(method))
                ok = joint[key]
                z = G[key]
                extreme = ((z[...,MET("valid")]==0) | (z[...,MET("z_rms")]>2.)
                           | (z[...,MET("xyz_rms")]>24.))
                for reference in ("model_average","slip_model"):
                    prior = joint[mask,j,k,:,ARM(reference)]
                    lost = prior & ~ok
                    rescued = ok & ~prior
                    harmed = int(lost.any(axis=1).sum())
                    rows.append(dict(family=family,law=law,arm=method,reference=reference,
                        holders=n,newly_failed_holders=harmed,upper95=upper95(harmed,n),
                        lost_windows=int(lost.sum()),rescued_windows=int(rescued.sum()),
                        new_extreme_holders=int((extreme&prior).any(axis=1).sum())))
    return rows


def _verdict(p,d,alarms,rates,distortion,contrasts,advisory,safety):
    def lookup(table):
        return {(r["family"],r["panel"],r["group"]):r for r in table}
    index,second = lookup(contrasts),lookup(advisory)
    top = lambda panel,group="strongest_all": index["all",panel,group]
    def beats(panel,group):
        item = top(panel,group)
        return item["gain_h"] >= .50 and item["lo95"]>0
    def safeguards(rows,method):
        harms = [r for r in safety if r["arm"]==method and r["family"]!="all"]
        assert len(harms)==12
        max_risk = max(r["upper95"] for r in harms)
        bound = lambda fam,panel: rows[fam,panel,"strongest_all"]["gain_h"]
        protect = (rows["all","quiet","strongest_all"]["lo95"]>=-.5
                   and all(bound(x,"quiet")>=-.25 for x in FAMILIES)
                   and all(bound("all",x)>=-.25 for x in p["laws"][:3]))
        stress = all(bound("all",x)>=-.25 for x in p["full_speed"])
        families = all(bound(x,"full_speed")>=-.25 for x in FAMILIES)
        return dict(quiet_protection=protect,stress_protection=stress,
                    family_protection=families,max_harm_upper=max_risk,
                    quiet_harm_pass=max_risk<.05,
                    passed=protect and stress and families and max_risk<.05)
    nominated = [r for r in rates if r["family"]=="all" and
                 r["clock"]+"/"+r["arm"]==p["nominee"]]
    retention = [r for r in distortion if r["family"]=="all" and
                 r["clock"]+"/"+r["arm"]==p["nominee"] and r["law"] in p["full_speed"]]
    risk = [r for r in alarms if r["family"]!="all" and r["clock"]=="fixed"
            and r["law"] in p["laws"][:3]]
    assert len(nominated)==10 and len(retention)==4 and len(risk)==6
    reliable = all(r["upper95"]<.05 for r in risk)
    intact = bool(d["valid"].all() and d["alarm_valid"].all()
                  and d["elapsed"].max() <= f.DEADLINE and d["alarm_s"].max() <= f.DEADLINE)
    main_safe = safeguards(index,"integrated")
    aux_safe = safeguards(second,"alert_integrated")
    operational = (intact and main_safe["passed"] and beats("full_speed","strongest_all"))
    half = (operational and beats("half_speed","strongest_all")
            and all(top(x)["gain_h"]>=-.25 for x in p["half_speed"]))
    alert_tests = [second["all","full_speed",group]
                   for group in ("strongest_all","always_integrated","deferred")]
    alert_ok = (intact and reliable and aux_safe["passed"] and
                all(r["gain_h"]>=.5 and r["lo95"]>0 for r in alert_tests))
    useful = all(r["joint"]>=.8*r["windows"] for r in nominated if r["law"] in p["full_speed"])
    preserved = all(r["affected"]>0 and r["affected_kept"]>=.90*r["affected"]
                    and r["affected_both_usable_kept"]>=.80*r["affected"] for r in retention)
    return dict(n=p["n"],nominee=p["nominee"],thresholds=p["thresholds"],
        tested_forecasts=int(d["valid"].size),invalid=int((~d["valid"]).sum()),
        max_s=float(d["elapsed"].max()),max_detector_s=float(d["alarm_s"].max()),
        software_valid=intact,quiet_warning_guard=reliable,safety=main_safe,
        advisory_safety=aux_safe,advisory_advantage=alert_ok,advisory_tests=alert_tests,
        full_speed_advantage=operational,half_speed_advantage=half,
        fixed_clock_advantage=operational and beats("full_speed","conditional_clock"),
        coupling_advantage=operational and beats("full_speed","uncoupled"),
        absolute_floor=useful,paired_marker_resistance=preserved,
        restricted_recommendation=operational and useful and preserved,
        primary=top("full_speed"),original=top("full_speed","all_original"),
        fixed=top("full_speed","strongest_fixed"),fixed_original=top("full_speed","fixed_original"),
        model_average=top("full_speed","model_average"),positions=top("full_speed","positions"),
        uncoupled=top("full_speed","uncoupled"),quiet=top("quiet"),slow=top("half_speed"),
        risk=risk,proxy=retention,locations=f.ADDRESSES,seconds=f.PRICE_S,
        forecast_windows=2,exposed_positions_per_window=2107,
        note="Simulated XYZ predictions only. No acquisition or hardware benefit established.")


def report(p,d,t,c,out,*,live,fixture_weights=None):
    live()
    _verify(p,d,t,c)
    G = _grade(p,d,t,live)
    joint = G[...,MET("pass")].astype(bool)
    proxy = _distortion(p,d,joint)
    alarms = _alarms(p,d,t,c)
    rates,delta = _rates(p,t,c,G,joint,proxy)
    w = weights(p,t["family"]) if fixture_weights is None else fixture_weights
    contrasts,pairs,ann,advisory = _compare(p,t,c,joint,w,live)
    safety = _quiet_safety(p,t,G,joint)
    decision = _verdict(p,d,alarms,rates,delta,contrasts,advisory,safety)
    results = []
    for name,table in [("forecasts",rates),("proxy",delta),("alarms",alarms),
                       ("contrasts",contrasts),("pairs",pairs),("announcement",ann),
                       ("safety",safety),("advisory",advisory)]:
        path = out/(name+".csv")
        g.table(path,table)
        results.append(path)
    g.save(out/"decision.json",decision)
    g.to_npz(out/"metrics.npz",grades=G,metrics=f.METRICS,arms=f.ARMS,clocks=p["clocks"],
             laws=p["laws"],**proxy)
    return results+[out/"decision.json",out/"metrics.npz"]
