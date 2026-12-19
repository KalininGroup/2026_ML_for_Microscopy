"""Original 1.18 underscore and voice-first mix. No samples, external score or recorded voice.
All notes below were written for the two localized films. Francisco Angulo de Lafuente / Agnuxo1Lab.
"""
from pathlib import Path
import math,json
import numpy as np
from scipy import signal
from scipy.io import wavfile
HOME=Path(__file__).resolve().parents[1]
OUT=HOME/'film/audio'
TIMES=json.loads((HOME/'film/timing.json').read_text(encoding='utf-8-sig'))
RATE=24000
L=round(TIMES['duration']*RATE)
RNG=np.random.default_rng(1181217)
PI=np.pi
def line(sec):
    return np.arange(round(sec*RATE),dtype='float64')/RATE
def contour(t,b):
    return np.sin(PI*.5*np.clip(t/b,0,1))**2
def hz(n):return 440*2**((n-69)/12)
def note(midi,seconds,warm):
    t=line(seconds)
    f=hz(midi)
    if warm:
        # A soft, slowly articulated ensemble with slight independent vibrato.
        voice=np.zeros_like(t)
        for j,cents in enumerate((-4.3,.5,4.2)):
            phase=RNG.uniform(0,2*PI)
            theta=2*PI*f*2**(cents/1200)*t+phase
            theta+=.067*np.sin(2*PI*(4.5+.10*j)*t+phase)*contour(t,1.7)
            theta+=.08*np.sin(2*PI*(.29+.03*j)*t+phase*.31)
            voice+=np.sin(theta)+.32*np.sin(2*theta+.66)+.14*np.sin(3*theta)+.053*np.sin(4*theta+.18)
        sound=voice*.39*contour(t,1.7)*contour(seconds-t,1.87)*(.93+.07*np.cos(2.4*t))
    else:
        # Inharmonic plucked strings, damped upper harmonics and a soft attack.
        sound=np.zeros_like(t)
        for harmonic,g in enumerate((1,.47,.23,.095,.044,.031,.018),1):
            omega=2*PI*f*harmonic*math.sqrt(1+.00017*harmonic**2)
            sound+=g*(.6*np.cos(omega*t)+.4*np.cos(omega*1.00135*t))*np.exp(-t*(.68+.19*harmonic))
        sound*=contour(t,.024)*contour(seconds-t,.62)
    return sound.astype('float32')
def add(dst,when,mono,gain,pan):
    start=round(when*RATE);length=min(len(mono),L-start)
    if length<=0:return
    theta=(pan+1)*PI/4
    for i,lev in enumerate([math.cos(theta),math.sin(theta)]):
        dst[start:start+length,i]+=mono[:length]*gain*lev
# Each cue contains bass, viola and upper strings, followed by spaced notes.
# The opening fifth returns as a sixth after the final measurement.
CUES=[
 (0.0,(38,57,65),[(.11,74),(.89,81),(3.4,77),(6.3,76)]),
 (7.0,(34,53,62),[(1.4,69),(3.0,65)]),
 (11.4,(41,60,69),[(.4,72),(2.24,79),(4.1,77)]),
 (17.7,(36,55,64),[(.2,76),(3.3,67)]),
 (23.0,(38,57,65),[(.2,69),(1.6,74)]),
 (29.0,(34,53,62),[(.25,65),(2.35,72),(4.6,74)]),
 (36.2,(43,58,65),[(.2,67),(2.5,74),(4.0,77)]),
 (42.7,(38,57,64),[(1.35,69),(3,76)]),
 (48.8,(34,53,62),[(.29,70),(1.65,77),(3.22,74)]),
 (54.9,(36,55,64),[(.5,67),(2.67,72),(5.38,76)]),
 (61.3,(41,57,60),[(.17,69),(2.6,77)]),
 (67.4,(43,58,62),[(.7,70),(2.56,74)]),
 (72.4,(36,55,64),[(.36,67),(1.9,72),(4.27,76)]),
 (78.1,(38,57,65),[(.35,74),(1.18,81),(4.0,77)]),
 (84.5,(34,53,62),[(.24,69),(3.7,65)]),
 (90.65,(41,60,69),[(.1,72),(3.2,77)]),
 (96.2,(43,58,65),[(1.0,67),(2.4,74)]),
 (101.6,(36,55,64),[(.24,72),(2.06,76),(4.23,79)]),
 (107.5,(34,53,62),[(.42,70),(2.9,77)]),
 (113.0,(38,57,65),[(.33,69),(1.6,74),(3.1,76)]),
 (118.4,(36,55,64),[(.12,67),(1.85,72),(4.4,76)]),
 (123.3,(34,53,62),[(.2,70),(1.36,77)]),
 (127.2,(41,57,62),[(.12,65),(1.0,72),(2.67,74),(5.04,81),(6.32,77)])]
def synth():
    out=np.zeros((L,2),dtype='float32')
    for j,(at,notes,solo) in enumerate(CUES):
        end=CUES[j+1][0] if j+1<len(CUES) else TIMES['duration']-.36
        for n,lev,pan in zip(notes,(.61,.39,.27),(-.08,-.43,.57)):
            add(out,at+.08,note(n,end-at+(1.45 if j+1<len(CUES) else 0),True),lev,pan)
        for dt,n in solo:
            add(out,at+dt,note(n,5.6,False),1.08,RNG.uniform(-.48,.48))
    t=line(3.2)
    for k in range(2):
        impulse=signal.sosfilt(signal.butter(2,3400,fs=RATE,output='sos'),RNG.standard_normal(len(t))*np.exp(-3.2*t))
        impulse[:round(.029*RATE)]=0
        impulse*=.52/np.linalg.norm(impulse)
        out[:,k]+=signal.fftconvolve(out[:,k],impulse.astype('float32'))[:L]
    mix=signal.sosfilt(signal.butter(2,[55,3900],fs=RATE,btype='bandpass',output='sos'),out,axis=0)
    mix*=contour(line(TIMES['duration'])[::-1],2.42)[:,None]
    return mix/np.max(np.abs(mix))
def rms(signal):return np.sqrt(np.mean(signal**2))
def main():
    music=synth()
    wavfile.write(OUT/'original.wav',RATE,music.astype('float32')*.81)
    for lang in ('en','es'):
        rate,y=wavfile.read(OUT/f'voice-{lang}.wav')
        assert rate==RATE and len(y)==L
        y=y.astype('float64')/2**31
        # A smooth gain envelope follows the cue schedule. Release between sentences stays gentle.
        times=line(TIMES['duration'])
        speech=np.zeros(L)
        for scene in TIMES['scenes']:
            for c in scene[lang]:
                a=max(0,round(RATE*(c['start']-.48)));b=min(L,round(RATE*(c['end']+.68)))
                t=times[a:b]
                speech[a:b]=np.maximum(speech[a:b],contour(t-c['start']+.48,.42)*contour(c['end']+.68-t,.65))
        amp=10**((-16.7-5.8*speech)/20.)
        bed=music*(rms(y)/rms(music))*amp[:,None]
        master=y[:,None]+bed
        master*=.916/np.max(np.abs(master))
        wavfile.write(OUT/f'mix-{lang}.wav',RATE,master.astype('float32'))
        print(lang,'RMS ratio dB music/voice',round(20*np.log10(rms(bed)/rms(y)),1),'peak',round(np.max(abs(master)),4))
if __name__=='__main__':main()
