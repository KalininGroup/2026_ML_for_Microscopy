"""Original development actor wrapper. Configure native DAC increments before invocation."""
import numpy as np
import hashlib
import afas_rl_v2 as af
DAC=None

class Cached:
    """Cache only deterministic image features. Actions always use the supplied actor."""
    def __init__(self):
        self.policy=af.RLPolicy()
        self.feats={}
        self.track=None
    def __getattr__(self,k):return getattr(self.policy,k)
    def features(self,img):
        key=hashlib.sha256(img.tobytes()).hexdigest()
        if key not in self.feats:self.feats[key]=self.policy.features(img)
        self.frame=key
        return self.feats[key]
    def act(self,obs):
        a=self.policy.act(obs)
        self.obs_hash=hashlib.sha256(obs.tobytes()).hexdigest()[:16]
        if self.track is not None:self.track.append((a,self.obs_hash))
        return a

def readback(sim):
    return (sim.get_focus()[0],*sim.get_stigmation())
def unit(after,before):
    vals=tuple((a-b)/d for a,b,d in zip(after,before,DAC))
    assert all(v==round(v) for v in vals)
    return tuple(map(int,vals))
def packed(p):return ' '.join(map(str,p))
def add(p,q):return tuple(a+b for a,b in zip(p,q))

def controller(sim,pol,target_fb,hist_fb,report,guard=None):
    """No absolute offsets, optimum, image indices, simulator flags or labels reach the actor."""
    origin=cur=readback(sim)
    fine=sim.get_focus()[1]
    obs_builder=af.ObservationBuilder(pol.meta)
    delta=last=None
    action_log=[]
    blocked=set()
    limits={}
    reversal=None
    reversed_once=False
    retrying=False
    for step in range(25):
        raw=sim.grab_image()
        feat=pol.features(af.prepare_roi(raw,pol.image_hw))
        obs=obs_builder.build(feat,last_action=last,step_delta=delta)
        action=pol.act(obs)
        top=action
        if guard and step<24:
            if guard in ('reverse','once','retry') and reversal is not None:
                action=reversal
                reversal=None
                reversed_once=True
            elif guard in ('action','direction','remember'):
                def allowed(index):
                    if index==pol.stop_action:return True
                    axis,amplitude=pol.moves[index]
                    j='ZXY'.index(axis)
                    sign=1 if amplitude>0 else -1
                    if guard=='remember':
                        lim=limits.get((j,sign))
                        return lim is None or sign*(cur[j]+amplitude*DAC[j]-lim)<=0
                    return (index if guard=='action' else (j,sign)) not in blocked
                if not allowed(top):
                    scores=pol.session.run(None,{pol.input_name:obs.reshape(1,-1).astype(np.float32)})[0][0]
                    assert int(np.argmax(scores))==top
                    action=next(int(i) for i in np.argsort(-scores,kind='stable') if allowed(int(i)))
        action_log.append((action,pol.obs_hash))
        at=readback(sim)
        row=dict(i=step,position=packed(unit(at,origin)),frame=pol.frame[:16],obs=pol.obs_hash,action=int(action),top=int(top))
        if action==pol.stop_action or step==24:
            reason='agent_stop' if action==pol.stop_action else 'max_steps'
            report(row,reason)
            return action_log,reason
        axis,size=pol.moves[action]
        k='ZXY'.index(axis)
        request=list(cur)
        rails=(af.CONFIG['FOCUS_MIN_DAC'],af.CONFIG['FOCUS_MAX_DAC']) if k==0 else (-af.CONFIG['STIG_MAX_DAC'],af.CONFIG['STIG_MAX_DAC'])
        request[k]=float(np.clip(cur[k]+size*DAC[k],*rails))
        requested_delta=unit(request,cur)
        if k==0:sim.set_focus_safe(request[0],fine)
        else:sim.set_stigmation(*request[1:])
        got=readback(sim)
        actual_delta=unit(got,at)
        if guard:
            assert target_fb
            sign=1 if size>0 else -1
            if got[k]!=request[k]:
                limits[(k,sign)]=got[k]
            if got==at:
                blocked.add(action if guard=='action' else (k,sign))
                if guard=='reverse' or (guard=='once' and not reversed_once):
                    reversal=next(i for i,(ax,v) in pol.moves.items() if ax==axis and v==-sign)
                if guard=='retry':
                    reversal=(next(i for i,(ax,v) in pol.moves.items() if ax==axis and v==-sign)
                              if retrying else action)
                    retrying=not retrying
            else:
                blocked.clear()
                retrying=False
        delta=actual_delta if hist_fb else requested_delta
        cur=got if target_fb else tuple(request)
        last=action
        row.update(axis=axis,ask=packed(unit(request,origin)),moved=packed(actual_delta),
                   got=packed(unit(got,origin)),hist=packed(delta),mismatch=int(tuple(request)!=got),
                   blocked=int(at==got))
        if report(row,''):return action_log,'left_area'
    raise AssertionError('cap')

