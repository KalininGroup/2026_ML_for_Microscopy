"""Offline, rule-based evidence triage. No controller calls or automated writes."""
RULES={
 'initialization':('Simulator initialization failure','Busy port or setup error','Check pinned environment and ports','Start a dedicated twin and repeat startup',False),
 'duplicate':('Duplicate acquisition','Repeated offset or stale frame','Reject duplicates before updating','Replay the trace with one repeated exposure',True),
 'budget':('Excessive acquisition budget','Unbounded refinement','Cap retries and count all acquisitions','Compare acquisition histograms with the release',True),
 'blank':('Insufficient image contrast','Weak texture or unsuitable imaging conditions','Reject blank data and bound contrast recovery','Vary noise and imaging contrast separately',True),
 'invalid':('Invalid displacement','Bad direction, aliasing or invalid geometry','Check units, tilt span and transverse shift','Test both signs with synthetic translated pairs',True),
 'excess':('Excessive correction','Pixel scale or tilt separation error','Reject before moving','Inject extreme translations and tiny separations',False),
 'registration':('Low-confidence registration','Noise, low feature contrast or repeated texture','Require independent evidence with bounded retry','Compare measured confidence at a changed defocus',True),
 'clipping':('Beam clipping','Partial disc or extreme illumination','Reject truncated discs and try a wider field once','Replay radial edge masks',True),
 'direction':('Wrong correction direction','Axis convention or gain sign may be wrong','Audit sign and coordinate transform','Test signed perturbations with a known axis',False),
 'calibration':('Incorrect calibration','Transfer gain, pixel pitch or tilt readout mismatch','Recheck geometry and gain','Measure response at two separations',False),
 'convergence':('Failure to converge','Uncertain slope or unresolved optimum','Bound iteration and require residual evidence','Replay successive residuals and confidence',False),
 'runtime':('Runtime exception','Vendor failure or unhandled input','Restore prior settings and propagate the error','Inject the same exception in a mock',False)
}

def classify(task,observed):
    """Return zero or more evidence records. Caller supplies trial-level measurements."""
    r=observed
    err=str(r.get('error') or '').lower()
    out=[]
    def emit(k,e,conf='high'):
        category,causes,repair,extra,auto=RULES[k]
        out.append(dict(task=task,category=category,observed=r,evidence=e,possible_causes=causes,
                        suggested_repair=repair,confidence=conf,recommended_experiment=extra,
                        autonomous_repair_appropriate=auto))
    if r.get('initialization_failed'):emit('initialization','No skill invocation')
    if r.get('duplicate') or 'duplicate' in err:emit('duplicate','Repeated sample indicated')
    if r.get('acquisitions',0)>r.get('budget',float('inf')):emit('budget','Count exceeded assigned cap')
    if r.get('blank') or 'contrast' in err or 'blank' in err:emit('blank','Image validity gate')
    if r.get('invalid_vector') or 'displacement' in err:emit('invalid','Vector or geometry gate')
    if r.get('limit_exceeded') or 'excessive' in err:emit('excess','Command bound exceeded')
    if r.get('confidence',float('inf'))<12 or 'parallax' in err:emit('registration','Peak gate or parallax rejection')
    if r.get('clipped') or 'disc' in err:emit('clipping','Incomplete beam evidence','medium')
    if r.get('start') is not None and r.get('end') is not None:
        if r['start']*(r['end']-r['start'])>0 and r.get('moved'):emit('direction','Residual moved farther in the same direction','medium')
    if r.get('calibration_mismatch'):emit('calibration','Independent calibration mismatch','medium')
    if 'converge' in err or (r.get('ok') is False and not err):emit('convergence','Endpoint outside tolerance or capped loop')
    if err:emit('runtime',r['error'])
    return out
