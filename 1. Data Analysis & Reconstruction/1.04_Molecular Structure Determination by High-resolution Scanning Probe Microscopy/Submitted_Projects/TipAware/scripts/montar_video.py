"""Assembles the 2–3 min video: slides of diapositivas_v2_en.pdf + recorded audio + subtitles.

Usage: python scripts/montar_video.py <audio folder> <output folder> [--tempo 1.06]
Needs ffmpeg (anlmdn, loudnorm, libass) and, for the subtitle timing, faster-whisper (--whisper <python>).

Steps:
1. Audio per slide: 80 Hz high-pass, non-local-means denoising (anlmdn, s = 3: lowers the background by about 20 dB
   without changing the voice level; afftdn barely moved it), pauses longer than 0.4 s shortened to 0.3 s, then
   loudnorm (EBU R128, −16 LUFS) and a slight speed-up without pitch change (atempo).
2. Each slide is shown while its audio lasts, plus a 0.45 s breath.
3. Subtitles: the text is the script's (what is read); the timing comes from faster-whisper word timestamps on the
   processed audio. They are burned into a band below the slide, and an .srt is also written.
"""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
PDF = ROOT / "informes/diapositivas/diapositivas_v2_en.pdf"
SR = 48000
W, H, SLIDE_H = 1920, 1080, 960          # diapositiva 1707×960 arriba, banda de 120 px para subtítulos

# Diapositiva → (audio, texto de los subtítulos). Texto = guion, con los cambios que se dijeron de verdad.
PLAN = [
    (1, "23.05.34 (1)", "Hi, we are Pedro Guzmán-Cacua and D. Aragón Giraldo, and our project is TipAware: side groups "
                        "of meteoritic molecules from HR-AFM, with honest uncertainty. And this is Challenge 1.4."),
    (2, "23.05.32", "These AFM images, taken with a CO tip, show a molecule from the Murchison meteorite. The carbon "
                    "skeleton is clear; the side groups are not. So we focus on one site, R, and ask which of ten "
                    "groups sits there."),
    (3, "23.05.32 (1)", "Our workflow treats every candidate alike: build it, simulate its image, score it against "
                        "the measurement, with criteria fixed before each run."),
    (4, "23.05.31", "And the simulation does reproduce what the tip sees, height by height."),
    (5, "23.05.31 (1)", "Quantum chemistry says the groups differ: the C–R bond density drops from nitrogen to oxygen "
                        "to sulfur. Can the tip, three ångströms above, see that?"),
    (6, "23.05.28", "On two known molecules, partly: the signal follows the density above each atom, but nitrogen "
                    "and oxygen look like carbon."),
    (7, "23.05.33", "Still, our scoring ranks the true atom first in all twelve combinations tested."),
    (8, "23.05.30 (1)", "At our site, however, changing the tip or the conformation moves the image more than "
                        "swapping amine for hydroxyl."),
    (9, None, "Better physics, with the full DFT density, pulls the groups apart, but only in simulation."),
    (10, "23.05.33 (1)", "On the real molecule number 4, hydrogen, amine and hydroxyl tie. Our answer is a "
                         "distribution, with hydrogen and hydroxyl most compatible, not a single group."),
    (11, "23.05.31 (2)", "On three more molecules, two proposed skeletons don't fit; the one that does hits the same "
                         "limit."),
    (12, "23.05.34", "We also trained a hierarchical classifier on 1200 simulated images, then tested it on unseen "
                     "tips and conformers. There it loses to matching the right simulation: 0.49 versus 0.83 for the "
                     "exact group, though its probabilities are better calibrated. For molecule number 4 it would "
                     "favour the amine, but our rule, fixed beforehand, was: no out-of-domain win, no answer."),
    (13, "23.05.29", "The bottleneck is the real tip, not the algorithm. Next: learn the tip from a known molecule "
                     "measured the same day, and record spectra on the site itself. Everything in this work is "
                     "reproducible on our GitHub."),
]


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def decode(path, af=None):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR)]
    if af:
        cmd += ["-af", af]
    out = subprocess.run(cmd + ["-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(out, np.float32).copy()


def encode(x, path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", str(path)],
                   input=x.astype(np.float32).tobytes(), check=True)


def speech_mask(x, hop=0.02, below_peak_db=13):
    """Voz = tramos a menos de 13 dB del percentil 90 (independiente de cuánto bajó el fondo al limpiar)."""
    w = int(SR * hop); n = len(x) // w
    r = 20 * np.log10(np.sqrt((x[:n * w].reshape(n, w) ** 2).mean(1)) + 1e-9)
    return r > np.percentile(r, 90) - below_peak_db, w


def shorten_pauses(x, min_pause=0.4, keep=0.3, fade=0.02):
    sp, w = speech_mask(x)
    keep_n, fade_n = int(keep * SR), int(fade * SR)
    # recorta silencio inicial y final a 0,15 s
    idx = np.flatnonzero(sp)
    a, b = max(0, idx[0] * w - int(0.15 * SR)), min(len(x), (idx[-1] + 1) * w + int(0.2 * SR))
    pieces, i, n = [], 0, len(sp)
    start = a
    while i < n:
        if not sp[i]:
            j = i
            while j < n and not sp[j]:
                j += 1
            s0, s1 = i * w, j * w
            if (j - i) * w / SR >= min_pause and s0 > a and s1 < b:
                pieces.append(x[start:s0 + keep_n // 2])
                start = s1 - keep_n // 2
            i = j
        else:
            i += 1
    pieces.append(x[start:b])
    out = pieces[0]
    for p in pieces[1:]:
        r = np.linspace(0, 1, fade_n)
        out = np.concatenate([out[:-fade_n], out[-fade_n:] * (1 - r) + p[:fade_n] * r, p[fade_n:]])
    return out


def chunks(text, maxw=9):
    words = text.split()
    out, cur = [], []
    for wd in words:
        cur.append(wd)
        fin = re.search(r"[.;:?]$", wd) and not re.fullmatch(r"[A-Z]\.", wd)
        coma = wd.endswith(",") and len(cur) >= 5
        if len(cur) >= maxw or (len(cur) >= 3 and fin) or coma:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    # un final de 1–2 palabras se une al anterior; un trozo cortado justo antes de una palabra suelta también
    merged = []
    for c in out:
        if merged and len(c) <= 2 and len(merged[-1]) + len(c) <= 11:
            merged[-1] = merged[-1] + c
        else:
            merged.append(c)
    return merged


def _norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def align(script_words, heard, t0, t1):
    """Tiempo (inicio, fin) de cada palabra del guion: las que casan con lo oído toman su marca; el resto se
    interpolan entre vecinas."""
    import difflib
    a = [_norm(w) for w in script_words]; b = [_norm(w[0]) for w in heard]
    st = [None] * len(a); en = [None] * len(a)
    for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            st[blk.a + k] = heard[blk.b + k][1]; en[blk.a + k] = heard[blk.b + k][2]
    xs = [i for i, v in enumerate(st) if v is not None]
    if not xs:
        g = np.linspace(t0, t1, len(a) + 1); return list(zip(g[:-1], g[1:]))
    ia = np.arange(len(a))
    s = np.interp(ia, [-1] + xs + [len(a)], [t0] + [st[i] for i in xs] + [t1])
    e = np.interp(ia, [-1] + xs + [len(a)], [t0] + [en[i] for i in xs] + [t1])
    return list(zip(s, np.maximum(e, s + 0.05)))


def srt_time(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audios"); ap.add_argument("salida")
    ap.add_argument("--tempo", type=float, default=1.06)
    ap.add_argument("--whisper", required=True, help="python con faster-whisper")
    ap.add_argument("--extra", nargs="*", default=[], help="diapo=archivo para audios añadidos (p. ej. 9=/ruta.m4a)")
    a = ap.parse_args()
    extra = {int(k): v for k, v in (e.split("=", 1) for e in a.extra)}
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())          # sin espacios en la ruta: el filtro subtitles no los admite

    # 1. audio por diapositiva
    gap = np.zeros(int(0.45 * SR), np.float32)
    seg_audio, durs = [], []
    for slide, clip, _ in PLAN:
        src = extra.get(slide) or (clip and Path(a.audios) / f"WhatsApp Audio 2026-12-17 at {clip}.mp4")
        if not src:
            x = np.zeros(int(3.5 * SR), np.float32)                 # sin audio: la diapositiva se ve 3,5 s
        else:
            x = decode(src, "highpass=f=80,lowpass=f=11000,anlmdn=s=3")
            x = shorten_pauses(x)
        x = np.concatenate([x, gap])
        seg_audio.append(x); durs.append(len(x) / SR)
    full = np.concatenate(seg_audio)
    encode(full, tmp / "crudo.wav")
    # loudnorm en dos pasadas + atempo
    m = run(["ffmpeg", "-hide_banner", "-i", str(tmp / "crudo.wav"), "-af",
             "loudnorm=I=-16:TP=-1.5:LRA=9:print_format=json", "-f", "null", "-"]).stderr
    st = json.loads(m[m.rindex("{"):m.rindex("}") + 1])
    ln = (f"loudnorm=I=-16:TP=-1.5:LRA=9:measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
          f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:offset={st['target_offset']}:linear=true")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp / "crudo.wav"), "-af",
         f"acompressor=threshold=-24dB:ratio=2.5:attack=8:release=120,{ln},atempo={a.tempo},aresample={SR}",
         "-ar", str(SR), str(out / "TipAware_audio.wav")])
    durs = [d / a.tempo for d in durs]
    starts = np.concatenate([[0], np.cumsum(durs)[:-1]])

    # 2. tiempos por palabra sobre el audio final (whisper) y subtítulos con el texto del guion
    words_json = tmp / "palabras.json"
    code = ("import json,sys;from faster_whisper import WhisperModel;"
            "m=WhisperModel('small.en',device='cpu',compute_type='int8',cpu_threads=8);"
            "s,_=m.transcribe(sys.argv[1],word_timestamps=True,beam_size=5);"
            "json.dump([(w.word,w.start,w.end) for x in s for w in x.words],open(sys.argv[2],'w'))")
    subprocess.run(["nice", "-n", "19", a.whisper, "-c", code, str(out / "TipAware_audio.wav"), str(words_json)], check=True)
    ww = json.load(open(words_json))
    srt, k = [], 1
    for (slide, clip, text), t0, d in zip(PLAN, starts, durs):
        t1 = t0 + d
        if not (clip or slide in extra):
            continue                                       # sin audio, sin subtítulo
        inside = [w for w in ww if t0 - 0.1 <= w[1] < t1]
        cs = chunks(text); total = sum(len(c) for c in cs); pos = 0
        times = align([wd for c in cs for wd in c], inside, t0, t1 - 0.45)
        for c in cs:
            s, e = times[pos][0], times[pos + len(c) - 1][1]
            e = max(e, s + 0.9)
            srt.append((k, s, min(e, t1 - 0.05), " ".join(c))); k += 1; pos += len(c)
    with open(out / "TipAware_subtitles.srt", "w") as f:
        for i, (k, s, e, t) in enumerate(srt):
            if i + 1 < len(srt):
                nxt = srt[i + 1][1]
                e = nxt - 0.02 if nxt - e < 1.2 else min(e + 0.4, nxt - 0.02)   # sin parpadeos entre frases
            f.write(f"{k}\n{srt_time(s)} --> {srt_time(e)}\n{t}\n\n")

    # 3. video: diapositivas + banda de subtítulos
    (tmp / "sub.srt").write_text((out / "TipAware_subtitles.srt").read_text())
    run(["pdftoppm", "-png", "-r", "300", "-scale-to-x", "1707", "-scale-to-y", str(SLIDE_H), str(PDF), str(tmp / "s")])
    pngs = sorted(tmp.glob("s-*.png"))
    lst = tmp / "lista.txt"
    with open(lst, "w") as f:
        for (slide, _, _), d in zip(PLAN, durs):
            f.write(f"file '{pngs[slide - 1]}'\nduration {d:.3f}\n")
        f.write(f"file '{pngs[PLAN[-1][0] - 1]}'\n")
    style = ("FontName=DejaVu Sans,FontSize=12,PrimaryColour=&H00202020,OutlineColour=&H00FFFFFF,BorderStyle=1,"
             "Outline=0,Shadow=0,MarginV=8,Alignment=2")
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(out / "TipAware_audio.wav"),
         "-vf", f"scale=1707:{SLIDE_H},pad={W}:{H}:(ow-iw)/2:0:white,fps=25,"
                f"subtitles={tmp / 'sub.srt'}:force_style='{style}'",
         "-c:v", "libopenh264", "-b:v", "3M", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out / "TipAware_video.mp4")])
    print("duración total (s):", round(sum(durs), 1))
    for (slide, clip, _), t0, d in zip(PLAN, starts, durs):
        print(f"diapositiva {slide:2d}: {t0:6.1f}–{t0 + d:6.1f} s  ({'SIN AUDIO' if not (clip or slide in extra) else (clip or Path(extra[slide]).name)})")


if __name__ == "__main__":
    main()
