# Sixth cut: v5's renderer with Dec 17's results (joint specimen + aberration fit, corrected twin fork, agent v4).
# Numbers as in summary.md.
#   cd video; $env:VID = "v6"; uv run python tts.py; uv run python v5render.py
VOICE = "en-US-AndrewNeural"
RATE = "+10%"
PAD = (0.15, 0.3, 0.3)


def sc(name, say):
    return {"kind": "scene", "name": name, "say": say}


SCENES = [
    sc("open",
       "{o1}A hundred on every seed for the corrector, through the organizers' own evaluator. "
       "{o2}The baseline scores zero; standard Ronchigram fits, ours included, hit a wall at ninety-six. "
       "{o3}Thirty-eight of the hundred and fifty images allowed."),
    sc("joint",
       "{j1}Standard fits treat the specimen as noise, so its texture biases every one. "
       "{j2}We fit the specimen too: one film and ten aberrations, from ten more images. "
       "{j3}On thirty-six random films the error falls from one point six five to zero point two three, "
       "{j4}and the film is learned from scratch every time."),
    sc("limit",
       "{l1}But Ronchigram simulators, the twin included, assume a point source. "
       "{l2}Give the gun a real size and the Thon rings fade. "
       "{l3}In our simulator one film in twelve aligns at one angstrom, none at two. "
       "{l4}Real Themis frames show no rings at all."),
    sc("fix",
       "{f1}So read the whole 4D scan. {f2}Each detector pixel's image shifts by the aberration gradient, "
       "{f3}and a blurred source cannot move it. {f4}The limit moves from one angstrom to five."),
    sc("twin",
       "{t1}Then the organizers' own twin, given the source size its STEM images already use, and a 4D scan mode. "
       "{t2}Standard Ronchigram fits: under half aligned at one angstrom, none at two. "
       "{t3}With the joint fit, forty of forty at one angstrom. "
       "{t4}The scan tuner: a hundred on every seed, up to three."),
    sc("agent",
       "{g1}Claude runs the alignment and is not told the source size. {g2}Where the rings hold, it tunes on them; "
       "where they don't, it scans. {g3}Thirty-one of thirty-one aligned, {g4}fifteen of them on held-out seeds."),
    sc("real",
       "{r1}On a real Themis scan with no Thon rings, {r2}parallax gives defocus sixty-six nanometers, and astigmatism, "
       "coma and three-fold all under one; {r3}the joint fit on ten separate blocks of two recordings agrees to one percent."),
    sc("honest",
       "{h1}Drift breaks a scan. One extra scan at a known defocus step calibrates it. "
       "{h2}The twin's one fixed film leaves the same offset on every seed. We never learn it across seeds: "
       "the joint fit starts blank in every episode, and gives the same gain on random films."),
    sc("end",
       "{e1}A hundred for the corrector, and a scan tuner that keeps aligning where the rings are gone. {hold:2.5}"),
]
