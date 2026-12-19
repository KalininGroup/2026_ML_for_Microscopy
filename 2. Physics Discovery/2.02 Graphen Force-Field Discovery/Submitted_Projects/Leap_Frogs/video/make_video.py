"""Build the ~2 min summary video for challenge 2.2, with a spoken narration.
Draft produced with AI assistance (Claude). The narration (video/narration.md, one paragraph per slide) is spoken by a
synthetic voice: Piper (pip install piper-tts), voice en_US-ljspeech-high (trained on the public-domain LJ Speech
recordings). Put the voice files into video/voices/ (not in git, 114 MB):
    https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/ljspeech/high  (.onnx and .onnx.json)
Each slide lasts as long as its paragraph. Without the voice files (or with VOICE=0) the video is silent with fixed
slide times. SPEED=<x> sets the speaking speed (Piper length scale, smaller = faster; default 0.88).
Own recording instead of the synthetic voice (any format ffmpeg reads: wav, mp3, m4a, ogg ...), in video/voice/:
    slide1.* ... slide8.*   one recording per slide; each slide then lasts as long as its recording, or
    full.*                  one recording spoken along the existing video; the slide times of the last build
                            (video/slide_times.json) are kept and the last slide is lengthened if the recording is longer;
                            with video/voice/cues.json ({"start_s": [7 start times of slides 2-8 in s]}) the slides
                            change at those times instead.
Recordings are brought to a common loudness; silence at the start and end of a per-slide recording is cut.
Clips from a speech service go the same way; add video/voice/synthetic.txt to keep "synthetic voice" in the footer.
Needs the challenge data (data/get_data.py), the result files in ff22/ and ffmpeg. Run from anywhere:
    python video/make_video.py        -> video/ff22_summary.mp4  (1920 x 1080, 30 fps), video/stills/"""
import os, re, sys, glob, json, math, wave, shutil, subprocess, tempfile
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ff22")
sys.path.insert(0, R); os.chdir(R)
from common import load, PX

plt.rcParams.update({"font.size": 20, "axes.titlesize": 21, "axes.labelsize": 20, "legend.fontsize": 15,
                     "legend.frameon": False, "axes.linewidth": 1.2, "lines.linewidth": 2.2})
W, H, DPI, FPS = 16, 9, 120, 30
NAVY, RED, BLUE = "#12355b", "#c0392b", "#257de0"
J = lambda f: json.load(open(os.path.join(R, f)))
VDIR = os.path.dirname(os.path.abspath(__file__))
VOICE = os.path.join(VDIR, "voices", "en_US-ljspeech-high.onnx")
SPEED = os.environ.get("SPEED", "0.88")
FOOT = ""
LEAD, TAIL = 0.4, 0.5  # silence before and after the speech of a slide (s)
SILENT = [9, 12.5, 16, 17, 15, 18, 20, 14]  # slide times without a voice
RATE = 22050


def recording(src, wav, trim):
    """Any audio file -> samples (int16, mono, RATE), loudness-normalised; trim cuts silence at both ends."""
    cut = "silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vn", "-af", (cut if trim else "") + "loudnorm=I=-16:TP=-1.5",
                    "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", wav], check=True)
    return samples(wav)


def samples(wav):
    with wave.open(wav) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def narration(tmp):
    """Sound for the slides. Returns (clips, slide times in s, source): source "own" (video/voice/slide1..8.*, one clip
    per slide), "full" (video/voice/full.*, one clip for the whole video), "piper" (narration.md spoken by Piper,
    one clip per slide) or None (silent)."""
    slide_time = lambda c: math.ceil((LEAD + len(c) / RATE + TAIL) * FPS) / FPS
    own = [sorted(f for f in glob.glob(os.path.join(VDIR, "voice", f"slide{n}.*")) if not f.endswith(".txt")) for n in range(1, 9)]
    full = sorted(glob.glob(os.path.join(VDIR, "voice", "full.*")))
    if all(own):
        clips = [recording(f[0], os.path.join(tmp, f"own{n}.wav"), True) for n, f in enumerate(own, 1)]
        times = [slide_time(c) for c in clips]
        for n, (c, t) in enumerate(zip(clips, times), 1): print(f"slide {n}: own recording {len(c) / RATE:5.1f} s, slide {t:5.1f} s")
        return clips, times, "own"
    if any(own): print("video/voice/: recordings for slides", [n for n, f in enumerate(own, 1) if not f], "are missing; not used")
    if full:
        c = recording(full[0], os.path.join(tmp, "full.wav"), False); cue = os.path.join(VDIR, "voice", "cues.json")
        if os.path.exists(cue):  # start of slides 2-8 in the recording (s), e.g. from the transcript; slides follow the speaker
            st = [0.0] + [float(x) for x in json.load(open(cue))["start_s"]]; assert len(st) == 8 and st == sorted(st)
            end = max(len(c) / RATE + TAIL, float(json.load(open(cue)).get("end_s", 0)))  # end_s: hold the last slide until then
            times = [math.ceil((b - a) * FPS) / FPS for a, b in zip(st, st[1:] + [end])]
        else: times = json.load(open(os.path.join(VDIR, "slide_times.json")))["slide_s"]
        extra = len(c) / RATE + TAIL - sum(times)
        if extra > 0: times[-1] = math.ceil((times[-1] + extra) * FPS) / FPS
        print(f"own recording {len(c) / RATE:.1f} s over slide times {times} (sum {sum(times):.1f} s)")
        return [c], times, "full"
    txt = open(os.path.join(VDIR, "narration.md"), encoding="utf-8").read()
    par = re.findall(r"^\*\*(\d+)\. [^*]+\*\*\s*(.+?)(?=\n\n|\Z)", txt, re.S | re.M)
    assert [int(n) for n, _ in par] == list(range(1, 9)), "narration.md: expected paragraphs 1-8"
    if os.environ.get("VOICE") == "0" or not os.path.exists(VOICE):
        print("no voice: silent video"); return None, list(SILENT), None
    clips, times = [], []
    for n, t in par:
        f = os.path.join(tmp, f"n{n}"); open(f + ".txt", "w", encoding="utf-8").write(" ".join(t.split()) + "\n")
        subprocess.run([sys.executable, "-m", "piper", "-m", VOICE, "-i", f + ".txt", "-f", f + ".wav", "--length-scale", SPEED],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clips.append(samples(f + ".wav")); times.append(slide_time(clips[-1]))
        print(f"slide {n}: speech {len(clips[-1]) / RATE:5.1f} s, slide {times[-1]:5.1f} s")
    return clips, times, "piper"


def new(title):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.text(0.04, 0.92, title, fontsize=34, fontweight="bold", color=NAVY, va="center")
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.865, 0.865], color=NAVY, lw=2))
    fig.text(0.96, 0.012, FOOT, fontsize=13, color="0.45", ha="right")
    return fig


def bullets(fig, items, x=0.04, y=0.80, size=23, width=0.40, gap=0.026):
    for it in items:
        big = it.startswith("!")
        t = fig.text(x, y, ("" if big else "•  ") + it.lstrip("!"), fontsize=size + (3 if big else 0), va="top", wrap=True,
                     fontweight="bold" if big else "normal", color=NAVY if big else "k")
        t._get_wrap_line_width = lambda w=width: w * W * DPI
        fig.canvas.draw()
        nl = len(t._get_wrapped_text().split("\n"))
        y -= nl * (size + (3 if big else 0)) * 1.3 / 72 / H + gap
    return y


def picture(fig, rect, name):
    a = fig.add_axes(rect); a.imshow(plt.imread(os.path.join(R, name)), interpolation="lanczos"); a.axis("off"); return a


def save(fig, path):
    fig.savefig(path, dpi=DPI); plt.close(fig)


def still(png, seconds, out):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", str(FPS), "-t", str(seconds), "-i", png,
                    "-vf", "scale=1920:1080", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), out], check=True)


def main():
    tmp = tempfile.mkdtemp(prefix="ff22video_"); seg = []
    S, F = load()
    global FOOT
    clips, T, source = narration(tmp)
    synth = source == "piper" or (source in ("own", "full") and os.path.exists(os.path.join(VDIR, "voice", "synthetic.txt")))
    FOOT = "ML for Microscopy Hackathon 3 · challenge 2.2 · AI-assisted" + (", synthetic voice" if synth else "")

    # ---- 1 title
    fig = new("From a STEM movie to a Si–C force field")
    bullets(fig, ["!The task", "50 frames of Si-doped graphene (HAADF-STEM, 100 kV, 33.5 s per frame; Valleti et al. 2021)",
                  "Find the Si–C interaction, validate it, predict the dynamics",
                  "!What we measure", "How long the Si–C bond is: from the images",
                  "How much energy breaks it: from the Si jumps the beam causes",
                  "!What we test", "Which atomistic model (MACE, xTB, DFT) gets both right, on data the fits never saw"],
            width=0.88, size=25)
    p = os.path.join(tmp, "s1.png"); save(fig, p); seg.append((p, T[0]))

    # ---- 2 movie
    mdir = os.path.join(tmp, "movie"); os.makedirs(mdir); lo, hi = np.percentile(S, [1, 99.7])
    for t in range(len(S)):
        fig = new("The data: only the Si sites move")
        a = fig.add_axes([0.04, 0.07, 0.42, 0.42 * W / H]); a.axis("off")
        a.imshow(np.clip((S[t] - lo) / (hi - lo), 0, 1), cmap="gray", interpolation="nearest")
        si = F[t][F[t][:, 2] == 1]
        a.scatter(si[:, 1], si[:, 0], s=330, facecolors="none", edgecolors="#f2a600", linewidths=2)
        L = 10 / PX; a.plot([500 - L, 500], [495, 495], color="white", lw=5); a.text(500 - L / 2, 483, "1 nm", color="white", ha="center", fontsize=17)
        a.set_xlim(0, S.shape[2] - 1); a.set_ylim(S.shape[1] - 1, 0)
        fig.text(0.52, 0.80, f"frame {t + 1}/{len(S)} · {t * 33.5 / 60:.1f} min", fontsize=28, fontweight="bold")
        bullets(fig, ["Circles: Si atoms (brighter than C)",
                      "A 3-fold Si jumps or disappears in 19 % of the frames",
                      "The carbon lattice away from Si and holes stays intact",
                      "!Two traps", "Each frame averages 33.5 s: bond-length spread is noise, not temperature. No Boltzmann inversion.",
                      "The atom finder is biased next to the bright Si. We fit images, not detected positions."],
                x=0.52, y=0.72, width=0.44, size=21, gap=0.022)
        save(fig, os.path.join(mdir, f"f{t:04d}.png"))
    mv = os.path.join(tmp, "movie.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{len(S) * FPS}/{round(T[1] * FPS)}", "-i", os.path.join(mdir, "f%04d.png"),
                    "-vf", "scale=1920:1080", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), mv], check=True)
    seg.append((mv, None))

    # ---- 3 force field
    fig = new("The force field: Si–C length fitted to the images")
    bullets(fig, ["Morse bond stretch + angle bend + out-of-plane term; C–C terms from MACE-MP-0 forces",
                  "38 image patches of 3-fold Si, averaged and compared with simulated images",
                  "On simulated images with a known answer the method is right to 0.004 Å (0.007 Å with noise)",
                  "!Seen from above: Si–C = 1.62 ± 0.05 Å.   Bond-length parameter: 1.91 Å (1.77–2.09)",
                  "Limit: a top view cannot see how far the Si sticks out of the sheet"], width=0.90, size=21, gap=0.016)
    picture(fig, [0.04, 0.025, 0.92, 0.425], "final_laws.png")
    p = os.path.join(tmp, "s3.png"); save(fig, p); seg.append((p, T[2]))

    # ---- 4 bond breaking
    dy = J("dynamics.json")["results"]["3f: jump or loss >1.1 Å"]; hd = J("dynamics_heldout.json") if os.path.exists(os.path.join(R, "dynamics_heldout.json")) else None
    lag = J("si_lag_check.json")
    fig = new("Bond breaking from the Si jumps")
    bullets(fig, ["A beam electron knocks a C next to the Si out of place; the Si moves into the gap",
                  f"We track every Si: a 3-fold Si leaves its site in {100 * dy['p']:.0f} % of frame pairs. Corrected for tracking errors: "
                  f"{lag['p']:.2f} jumps per frame ({lag['p68'][0]:.2f}–{lag['p68'][1]:.2f})",
                  "Rate ÷ electron dose = cross-section; knock-on theory (McKinley–Feshbach, with thermal vibration) turns it into a threshold energy",
                  "!C next to Si: 16.4–17.1 eV (one jump per displaced C).   Pristine C: 21 eV",
                  "A 100 kV electron gives a resting C at most 20.1 eV: the pristine lattice survives, Si sites do not",
                  "Check on unseen frames: rates from the first half predict 10 of 12 event counts in the second half"],
            width=0.45, size=20, gap=0.022)
    a = fig.add_axes([0.58, 0.16, 0.37, 0.60]); D = __import__("pickle").load(open(os.path.join(R, "si_disp.pkl"), "rb"))
    v = np.array(D["3f"])[:, 1]; a.hist(v[v <= 2.9], np.arange(0, 3.01, 0.1), color=BLUE); a.set_xlim(0, 3)
    a.axvline(1.1, color="k", ls="--", lw=1.5); a.text(1.16, a.get_ylim()[1] * 0.93, "jump", fontsize=18)
    for x0 in (1.42, 2.46): a.axvline(x0, color="0.6", ls=":", lw=1.5)
    a.set_xlabel("Si displacement to the next frame (Å)"); a.set_ylabel("count"); a.set_title(f"3-fold Si, n = {len(v)} ({(v > 2.9).sum()} lost, not shown)")
    p = os.path.join(tmp, "s4.png"); save(fig, p); seg.append((p, T[3]))

    # ---- 5 ladder (ready-made 1920 x 1080 slide from ladder_nice.py)
    seg.append((os.path.join(R, "ladder_nice_video.png"), T[4]))

    # ---- 6 simulated movie: bullets on top, the beam-driven MD movie (beam_md_viz.py) loops below
    bf = J("beam_film_edge_check.json"); sm, mo = bf["simulation"], bf["movie_same_region"]
    fig = new("The DFT-trained model simulates the movie")
    bullets(fig, ["Fine-tuned MACE (v2), started from the movie's first frame, driven by beam impacts; no rate fitted",
                  f"!Atoms lost per frame: {sm['atoms_lost_per_frame']:.1f} (movie {mo['atoms_lost_per_frame_fit']:.1f}).   Si at hole edges: "
                  f"{sm['hole_edge_and_other']['jump_1p1_2p9']:.2f} jumps per frame (movie {mo['hole_edge_and_other']['jump_1p1_2p9']:.2f})",
                  "Si in intact lattice jump about half as often as observed; observed jumps do not follow the bonds: mechanism open"],
            y=0.83, width=0.92, size=19, gap=0.010)
    p = os.path.join(tmp, "s6.png"); save(fig, p); p6 = os.path.join(tmp, "s6.mp4")
    clip = os.path.join(VDIR, "beam_md", "beam_md_film_edge_s3.mp4"); cw = 1180  # clip is 1920 x 886
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", str(FPS), "-i", p, "-stream_loop", "-1", "-i", clip,
                    "-filter_complex", f"[0:v]scale=1920:1080[bg];[1:v]fps={FPS},scale={cw}:-2[c];[bg][c]overlay=(W-w)/2:H-h-36",
                    "-t", str(T[5]), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), p6], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.1", "-i", p6, "-frames:v", "1", "-update", "1", os.path.join(tmp, "s6_still.png")], check=True)
    seg.append((p6, None))

    # ---- 7 other voltages
    f = J("kv_forecast.json"); k = np.array(f["kV"]); c1 = np.array(f["spread"]); c0 = np.array(f["no_spread"])
    i60, i80, i100 = (list(k).index(x) for x in (60, 80, 100))
    fig = new("Other voltages: a forecast with nothing fitted")
    bullets(fig, ["At 60 kV an electron gives a C at most 11.6 eV, below every threshold: jumps need a C already moving towards the beam",
                  "The threshold is not one number: lattice vibration spreads it by about 1 eV",
                  "!With this spread the model gives the measured 60/55 kV ratio: 9.8 vs 9.9 ± 1.5",
                  f"Absolute 60 kV rate: {f['susi2014_60kV_b'][0] / c1[i60]:.0f}× too low, about 1 eV of threshold. A localised electronic excitation "
                  "(TDDFT: 1.1–1.4 eV) could supply it, if it lives long enough",
                  f"!Testable: at 80 kV about {c1[i100] / c1[i80]:.0f}× fewer jumps per electron than at 100 kV"],
            width=0.45, size=20, gap=0.022)
    a = fig.add_axes([0.59, 0.16, 0.36, 0.60])
    a.fill_between(k, f["spread_lo"], f["spread_hi"], color=BLUE, alpha=0.25, lw=0); a.plot(k, c1, color=BLUE, lw=3.5, label="model + threshold spread")
    a.plot(k, np.where(c0 > 0, c0, np.nan), color="0.45", ls=":", lw=2.5, label="model, fixed thresholds")
    eb = lambda x0, mm, **kw: a.errorbar([x0], [mm[0]], yerr=[[mm[0] - mm[1]], [mm[2] - mm[0]]], capsize=6, ms=13, elinewidth=2.5, zorder=5, ls="none", **kw)
    eb(100, f["movie_100kV_b"], marker="o", color=RED, label="this movie"); eb(60, f["susi2014_60kV_b"], marker="s", color="k", label="Susi 2014")
    a.set_yscale("log"); a.set_ylim(1e-4, 300); a.set_xlim(44, 121); a.set_xlabel("beam voltage (kV)"); a.set_ylabel("Si jump cross-section (barn)")
    a.legend(loc="lower right")
    p = os.path.join(tmp, "s7.png"); save(fig, p); seg.append((p, T[6]))

    # ---- 8 results and limits
    fig = new("Results and limits")
    bullets(fig, ["!Results", "Si–C = 1.62 ± 0.05 Å seen from above, fitted to the images",
                  "The C next to Si is displaced at 16.4–17.1 eV, about 4 eV less than in pristine graphene",
                  "A DFT-trained MACE model, with no rate fitted, reproduces hole growth and the jumps of Si at hole edges",
                  f"Forecast: about {c1[i100] / c1[i80]:.0f}× fewer Si jumps per electron at 80 kV",
                  "!Limits", "Nominal dose (±30 % moves the threshold by about 1 eV); a top view cannot see the Si height",
                  "0.5 ps simulated per impact, one region, 25 frames; the jump mechanism is open",
                  "!Code, data and every number: public GitHub repository"], width=0.90, size=21, gap=0.022)
    p = os.path.join(tmp, "s8.png"); save(fig, p); seg.append((p, T[7]))

    # ---- assemble
    parts = []
    for j, (src, sec) in enumerate(seg):
        if sec is None: parts.append(src)
        else:
            out = os.path.join(tmp, f"p{j}.mp4"); still(src, sec, out); parts.append(out)
    lst = os.path.join(tmp, "list.txt"); open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    V = os.path.join(R, "..", "video"); out = os.path.join(V, "ff22_summary.mp4")
    sound = []
    if clips is not None:  # one sound track: each clip starts LEAD after its slide begins
        track = np.zeros(int(round(sum(T) * RATE)) + RATE, np.int16); t0 = 0.0
        if source == "full": track[:len(clips[0])] = clips[0][:len(track)]
        else:
            for c, d in zip(clips, T):
                i = int(round((t0 + LEAD) * RATE)); track[i:i + len(c)] = c; t0 += d
        wav = os.path.join(tmp, "track.wav")
        with wave.open(wav, "w") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(track.tobytes())
        sound = ["-i", wav, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-shortest"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst] + sound + ["-c:v", "libx264", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", out], check=True)
    os.makedirs(os.path.join(V, "stills"), exist_ok=True)
    for j, (src, sec) in enumerate(seg):
        if sec is not None: shutil.copy(src, os.path.join(V, "stills", f"slide{j + 1}.png"))
    shutil.copy(os.path.join(tmp, "s6_still.png"), os.path.join(V, "stills", "slide6.png"))
    shutil.copy(os.path.join(mdir, "f0025.png"), os.path.join(V, "stills", "slide2_movie_frame.png"))
    if source != "full": json.dump(dict(slide_s=T, voice=source), open(os.path.join(V, "slide_times.json"), "w"))
    shutil.rmtree(tmp); print("written", out)


if __name__ == "__main__":
    main()
