"""Simulador aproximado; estados sintéticos, nunca bonds del dataset real.

Matched: observaciones de la emisión v5 con CTMC exacta entre observaciones.
Stress: integra difusión durante los eventos, añade error de posición y tasas
individuales. No modela ni identifica por separado koff y kdig.
"""
import numpy as np
import pandas as pd

def simulate(profile, config, seed, matched=True):
    rng=np.random.default_rng(seed);N=6;dt=1.;nf=int(config['max_steps'])+1
    nominal=dict(D_anchor=float(profile.D_anchor),off=float(profile.c),kon_c=float(profile.kon_c),koff_kdig=float(profile.koff_kdig),sigma_D=float(profile.sigma_D),pi=[.95]+[.01]*5)
    true=dict(nominal)
    for key in ['D_anchor','off','kon_c','koff_kdig']:
        true[key]*=float(np.exp(rng.normal(0,.12)))
    sigma=float(rng.uniform(0,.06)) if not matched else 0.
    rows=[];truth=[];max_steps=int(config['max_steps'])
    for tid in range(int(config['tracks_per_domain'])):
        start=int(rng.integers(0,max(1,nf//3)))
        x,y=rng.uniform(0,100,2);k=1;e=float(np.exp(rng.normal(0,true['sigma_D'])))
        on=true['kon_c']*(rng.uniform(.8,1.2) if not matched else 1)
        loss=true['koff_kdig']*(rng.uniform(.8,1.2) if not matched else 1)
        for step in range(min(max_steps,nf-start)):
            # Initial and final observations are retained; random missing frames inside.
            if step==0 or rng.random()>=float(config['gap_probability']):
                rows.append((tid+1,start+step,x+rng.normal(0,sigma),y+rng.normal(0,sigma)))
                truth.append(k)
            old=k;remaining=dt;integrated=0.
            while remaining>0 and k>0:
                birth=on*(N-k);death=loss*k;rate=birth+death
                wait=float(rng.exponential(1/rate)) if rate>0 else np.inf
                duration=min(remaining,wait)
                integrated+=duration*e/(k/true['D_anchor']+true['off']);remaining-=duration
                if wait<=duration:
                    k+=1 if rng.random()<birth/rate else -1
            if k==0:break
            variance=2*e/(old/true['D_anchor']+true['off']) if matched else 2*integrated
            x,y=np.array([x,y])+rng.normal(0,np.sqrt(variance),2)
    frame=pd.DataFrame(rows,columns=['track_id','frame','x_um','y_um'])
    return frame,np.asarray(truth,np.int16),nominal,dict(seed=seed,matched=bool(matched),localization_sigma=sigma,truth_parameters=true,n_frames=nf,dt_s=dt)
