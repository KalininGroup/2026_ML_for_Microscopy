"""Practice only. Keep beside hunt_track_short.py and asic_nav.py in the handoff.
python P5_track_short_v2.py --resume-here --debug-frames --submit-practice
python P5_track_short_v2.py --debug-frames --submit-practice
Recovery reads the original hunt_runs/track_short summary and log (or --source).
No submission unless explicitly requested, at most one per invocation.
"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path
import numpy as np
import hunt_track_short as base

AN = base.AN
HC = AN.HC
PID = 'try-hunt-track-short'
ROOT = Path(__file__).resolve().parent / 'hunt_runs'


def peak_search(key, start, step, clip, sample, extensions=4):
    """Extend in the improving direction. Never turn a boundary into a peak."""
    points = {}
    def add(x):
        x = float(clip(key, x))
        if not any(abs(x - y) < 1e-12 for y in points):
            val = float(sample(key, x))
            if not math.isfinite(val) or val <= 0:
                raise HC.Stop('Invalid sharpness measurement')
            points[x] = val
    for i in (0, -1, 1, -2, 2):
        add(start + i*step)
    for _ in range(extensions):
        best = max(points, key=points.get)
        if min(points) < best < max(points):
            break
        n = len(points)
        add(best + (-step if best == min(points) else step))
        if len(points) == n:
            break
    best = max(points, key=points.get)
    xs = sorted(points)
    inside = xs[0] < best < xs[-1]
    status = 'argmax' if inside else 'edge'
    if max(points.values()) < 1.025 * min(points.values()):
        status, best = 'flat', xs[min(range(len(xs)), key=lambda i: abs(xs[i]-start))]
    return dict(key=key, best=best, status=status, step=step,
                curve=[dict(x=x, mean=points[x]) for x in xs])


class ShortV2(base.TrackShort):
    final_px = 33.0

    def guard(self):
        super().guard()
        if getattr(self, '_next_budget', 0) <= self.sc.frames:
            run = self.sess.state().get('run') or {}
            self._next_budget = self.sc.frames + 6
            if (run.get('actions_used') or 0) >= self.budget['actions'] - 15 or (
                    run.get('time_used') or 0) >= self.budget['time'] - 60:
                raise HC.Stop('Low practice budget')
            if (run.get('attempts_used') or 0) >= 3:
                raise HC.Stop('No practice attempts left')

    def frame(self):
        img, ro = super().frame()
        if ro.get('charging') and float(ro.get('mag') or 0) >= 1250:
            for _ in range(2):
                self.guard()
                old = float(self.sc.cur['dwell'])
                new = self.sc.clip('dwell', old*.55)
                if new >= old:
                    break
                self.log(f'  Charging during verification. Reducing dwell to {new*1e6:.2f} us')
                self.sc.set(dwell=new)
                img, ro = super().frame()
                if not ro.get('charging'):
                    break
        return img, ro

    def survey_window(self):
        if self.args.resume_here:
            return
        return super().survey_window()

    def window_model(self):
        if self.args.resume_here:
            return self.model
        return super().window_model()

    def setup(self):
        if not self.args.resume_here:
            return super().setup()
        old = self.previous
        self.model = old['window_model']
        self.Jn = np.asarray(old['mapping']['Jn'], dtype=float)
        self.S.update(window_model=self.model, mapping=old['mapping'])
        x, y = old['final']['answer']
        cur = self.sc.cur
        if math.hypot(cur['stageX']-x, cur['stageY']-y) > 1.0e-6 or abs(
                cur['mag']/old['final']['mag']-1) > .02 or cur['detector'] != 'bse':
            raise HC.Stop('Saved P5 target no longer in the same view. Use a full search.')
        self.guard()
        self.log('Rechecking the current P5 view without a survey or alignment reset.')
        ro = self.sess.readouts()
        if (ro.get('scan') or {}).get('frozen'):
            for action in ('resume', 'live', 'unfreeze'):
                if action in self.sc.actions:
                    self.sess.act(action)
                    break
        self.sc.set(**self._slow_kw(self.sc, cur['mag']))

    def scan(self):
        if self.args.resume_here:
            x, y = self.previous['final']['answer']
            self.scan_good = [dict(sx=x, sy=y, score=1., ok=True)]
            return self.scan_good
        if self.layer not in self.model['layers']:
            raise HC.Stop('Cannot identify M3')
        candidates = super().scan()
        if self.scan_good or self.args.layer_order != 'auto':
            return candidates
        bands = self.model['bands']
        first = self.model['layers']['M3']
        alt = 1 if self.model['top_end'] == 'hi' else len(bands)-2
        if len(bands) != 4 or first == alt or not self.model.get('alternating'):
            return candidates
        self.guard()
        self.log('No passing bridge. Testing the opposite four-band order.')
        self.S['first_scan'] = self.S.get('scan')
        self.model['top_end'] = 'hi' if alt == 2 else 'lo'
        self.model['rule'] = 'alternative after empty scan'
        for i,b in enumerate(bands):
            b['layer'] = 'M' + str(i+1 if alt == 2 else 4-i)
        self.model['layers'] = {b['layer']:i for i,b in enumerate(bands)}
        return super().scan()

    def verify(self, cand):
        if not self.args.resume_here:
            return super().verify(cand)
        detect = self.make_detect(self.target_band())
        img, ro = self.frame()
        hit = detect(img, ro, HC.image_centre(img.shape))
        if not hit or not self.state['last_det'].get('ok'):
            raise HC.Stop('Saved bridge not confirmed on a new image')
        xy = HC.stage_of_pixel(ro, hit[:2], self.Jn, img.shape)
        if math.hypot(xy[0]-cand['sx'], xy[1]-cand['sy']) > .5e-6:
            raise HC.Stop('Bridge does not match the saved estimate')
        return {'found': True}, detect

    def final_focus(self, band):
        sc = self.sc

        sc.set(**self._fast_kw(sc, sc.cur['mag']))
        curves = []
        self.S['focus_trials'] = curves
        detect = self.make_detect(band)

        def fresh():
            self.guard()
            img, ro = self.frame()
            if ro.get('charging') or ro.get('touchAlarm') or (ro.get('scan') or {}).get('frozen'):
                raise HC.Stop('Need live uncharged frames for focus')
            return img, ro

        def metric_here():
            img, ro = fresh()
            hit = detect(img, ro, HC.image_centre(img.shape))
            if not hit or hit[2] < 15:
                raise HC.Stop('Bridge lost or too small for focus')
            return base.particle_metric(hit[:2], hit[2]), ro

        metric, ro = metric_here()
        step = float(np.clip(AN.focus_step(ro, .4), 3e-6, 12e-6))
        def sample(key, x):
            sc.set(**{key:x})
            return metric(*fresh())

        def sweep(key, delta, repeats=1):
            start = float(sc.cur[key])
            def averaged(k,x):
                vals = [sample(k,x)]
                for _ in range(repeats-1):
                    vals.append(metric(*fresh()))
                return float(np.mean(vals))
            r = peak_search(key, start, delta, sc.clip, averaged)
            curves.append(r)
            sc.set(**{key:r['best']})
            self.log(f"  {key} step {delta:.4g} best {r['best']:.9g} ({r['status']})")
            return r

        sweep('focus', step)
        if not self.args.no_stig:
            for key in ('stigX','stigY'):
                if sc.has(key):
                    sweep(key, .075)
            sweep('focus', step)
            for key in ('stigX','stigY'):
                if sc.has(key):
                    r = sweep(key, .03)
                    if r['status'] == 'edge':
                        raise HC.Stop(key + ' still improving at the search boundary')
        sc.set(**self._slow_kw(sc, sc.cur['mag']))
        metric, ro = metric_here()
        # Only this post-stigmation sweep can authorize submission.
        final = sweep('focus', step/2, 2)
        if final['status'] == 'flat':
            final = sweep('focus', step, 2)
        if final['status'] != 'argmax':
            raise HC.Stop('No interior focus peak after stigmation')
        peak = max(p['mean'] for p in final['curve'])
        scores = []
        prior = None
        for i in range(2):
            img, ro = fresh()
            if prior is not None and np.array_equal(img, prior):
                raise HC.Stop('Duplicate confirmation frames')
            prior = img.copy()
            hit = detect(img, ro, HC.image_centre(img.shape))
            if not hit or not self.state['last_det'].get('ok'):
                raise HC.Stop('Bridge not confirmed after focus')
            scores.append(float(metric(img, ro)))
            self.snap(f'focus_confirm_{i}', img, force=True)
        fb = dict(status=final['status'], focus=sc.cur['focus'], peak=peak,
                  confirmation=scores, method='post-stig slow sweep')
        self.S['final_focus'] = fb
        if not all(math.isfinite(s) and s >= .85*peak for s in scores):
            raise HC.Stop('Slow frames did not reproduce the selected peak')
        return fb

    def final_checks(self, img, ro, det, last, lock, fb):
        checks = super().final_checks(img,ro,det,last,lock,fb)
        checks['verified_focus'] = fb.get('status') == 'argmax' and len(fb.get('confirmation',[])) == 2
        checks['two_lock_frames'] = len(lock.get('answers', [])) >= 2
        if self.args.resume_here:
            x,y = self.previous['final']['answer']
            checks['same_bridge'] = math.hypot(lock['x']-x,lock['y']-y) < .5e-6
        self._next_budget = 0
        self.guard()
        self.S['before_submission'] = self.sess.state().get('run')
        return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--resume-here', action='store_true')
    ap.add_argument('--source', type=Path, default=ROOT/'track_short')
    ap.add_argument('--debug-frames', action='store_true')
    ap.add_argument('--submit-practice', action='store_true')
    ap.add_argument('--layer-order', choices=('auto','hi','lo'), default='hi')
    ap.add_argument('--no-stig', action='store_true')
    args = ap.parse_args()
    args.detector, args.final_stig, args.stig_step = 'bse', True, .03
    log = HC.RunLog('track_short_v2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'), root=str(ROOT))
    log.summary.update(practice_id=PID, resume=args.resume_here, layer_order=args.layer_order)
    client = HC.client_from_env()
    try:
        old = None
        if args.resume_here:
            old = json.loads((args.source/'summary.json').read_text(encoding='utf-8-sig'))
            if (old.get('practice_id') != PID or not old.get('final',{}).get('ok')
                    or old.get('verdict',{}).get('reason') != 'target not sharp'):
                raise HC.Stop('Need the original P5 summary with target not sharp')
            sessions = [s for s in client.sessions() if HC._cid(s.challenge)==PID]
            history = (args.source/'log.txt').read_text(encoding='utf-8-sig')
            if len(sessions)!=1 or f'practice session {sessions[0].id} verified for {PID}' not in history:
                raise HC.Stop('No matching open P5 practice session. Use full search.')
            sess = HC.SafeSession(client,sessions[0],PID,allow_submit=args.submit_practice,max_submits=1)
            sess.verify()
            run = sess.state().get('run') or {}
            if run.get('attempts_used',3) >= 3 or run.get('actions_used',420) > 335 or run.get('time_used',1200) >= 1050:
                raise HC.Stop('Insufficient or unknown remaining practice budget')
        else:
            sess = HC.open_practice(client,PID,log=log,allow_submit=args.submit_practice,max_submits=1)
            if sess is None:
                raise HC.Stop('Practice unavailable')
        agent = ShortV2(sess,HC.Scope(sess,log),log,args,PID)
        agent.previous = old
        agent.run(submit=args.submit_practice)
    except (HC.Stop,HC.SafetyError,OSError,ValueError,KeyError) as exc:
        log(f'Stopped: {exc}')
        log.save(result=str(exc))
    finally:
        print('Results',log.dir)
        if hasattr(client,'close'):
            client.close()


if __name__ == '__main__':
    main()
