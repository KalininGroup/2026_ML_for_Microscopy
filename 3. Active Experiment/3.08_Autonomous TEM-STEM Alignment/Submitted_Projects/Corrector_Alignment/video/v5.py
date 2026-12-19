# Fifth cut: c4's content on a new motion renderer (v5render.py). Narration only here; each scene's look is a
# draw function in v5render.py keyed to these markers. Numbers as in c4.py and summary.md.
#   cd video; $env:VID = "v5"; uv run python tts.py; uv run python v5render.py
VOICE = "en-US-AndrewNeural"
RATE = "+10%"
PAD = (0.15, 0.3, 0.3)


def sc(name, say):
    return {"kind": "scene", "name": name, "say": say}


SCENES = [
    sc("open",
       "{o1}Ninety-six point seven on the official leaderboard. {o2}The baseline: forty-seven. "
       "{o3}The corrector aligned every seed with twenty-eight of the hundred and fifty images allowed."),
    sc("limit",
       "{l1}But Ronchigram simulators, the twin included, assume a point source. "
       "{l2}Give the gun a real size and the Thon rings fade. "
       "{l3}In our simulator one film in twelve aligns at one angstrom, none at two. "
       "{l4}Real Themis frames show no rings at all."),
    sc("fix",
       "{f1}So read the whole 4D scan. {f2}Each detector pixel's image shifts by the aberration gradient, "
       "{f3}and a blurred source cannot move it. {f4}The limit moves from one angstrom to five."),
]

SCENES += [
    sc("twin",
       "{t1}Then the organizers' own twin, given the source size its STEM images already use, and a 4D scan mode. "
       "{t2}Ten official seeds. Our Ronchigram entry: six aligned at one angstrom, none at two. "
       "{t3}The scan tuner: a hundred on every seed at one and two, a minute each, at about forty times the dose; {t4}nine of ten at three."),
    sc("agent",
       "{g1}Claude runs the alignment and is not told the source size. {g2}Where the rings hold, it tunes on them; "
       "where they don't, it scans. {g3}Twenty-nine of thirty aligned, {g4}and on the one it missed, it stopped "
       "and said so."),
    sc("real",
       "{r1}On a real Themis scan with no Thon rings, {r2}parallax gives defocus sixty-six nanometers, and astigmatism, "
       "coma and three-fold all under one; {r3}the energy-filtered recording agrees to about one percent."),
    sc("honest",
       "{h1}Drift breaks a scan. One extra scan at a known defocus step calibrates it: three of ten becomes nine. "
       "{h2}The twin's one fixed film leaves the same small error on every seed. Learning it would add seven points "
       "and transfer to no microscope, so we didn't."),
    sc("end",
       "{e1}Ninety-six point seven on the leaderboard, and a scan tuner that keeps aligning where the rings are gone. {hold:2.5}"),
]
