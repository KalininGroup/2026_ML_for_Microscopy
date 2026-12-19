# Miro card 2.11 — transcription

- **Board:** *Microscopy Hackathon 3* —
  <https://miro.com/app/board/uXjVH5mMH78=/?share_link_id=878404743989>
  (short form <https://miro.com/app/board/uXjVH5mMH78=/>). View-only through the shared link;
  canvas-rendered, so it needs a browser.
- **Location:** *Problems board* → section **2. Physics Discovery** → second row, first (and
  only) card of that row, below cards 2.1–2.10. Pink card, like the rest of the section.
- **Transcribed:** 15 December 2026, from the board at 50 % zoom in a browser.
- **Check:** the text is word for word identical to the organisers' file
  [`2.11_README.md`](2.11_README.md) (copied verbatim in this folder from
  `KalininGroup/2026_ML_for_Microscopy`). The only difference is presentation: on the card
  the section names are bold paragraphs instead of Markdown headings.

---

**2.11. Single-Bond Kinetics from Particle Diffusion (Horacio Andrés Vargas Guzman, ICMAB)**

**Challenge**

Bacteriophages such as P22 and 9NA infect bacteria by delivering their DNA across the cell outer
membranes into the cytoplasm. Before genome delivery, they must traverse the glycan-rich layer
formed by the O-antigen chains of lipopolysaccharide (LPS). These phages carry six trimeric
tailspikes that bind and cleave O-antigen chains, helping position the particle near the outer
membrane. Attachment need not involve all six tailspikes simultaneously.

This process can be characterised by incorporating LPS into a supported lipid bilayer and
tracking phage attachment, motion and detachment. While attached, phage particles diffuse
laterally with the LPS molecules to which they are bound. Their mobility is expected to depend on
the number of LPS molecules engaged by each particle. Experimentally, particles exhibit
relatively high mobility immediately after attachment, slow down considerably, and then become
more mobile again before detaching.

**Input**

Trajectories of P22 and 9NA bacteriophages tracked during attachment, motion and detachment on a
supported lipid bilayer containing LPS.

**Expected output**

An analysis pipeline that can reliably infer the number of simultaneous phage–LPS bonds from
viral trajectories and resolve individual binding and bond-loss events at each tail fibre,
including bond loss through dissociation or enzymatic cleavage. The goal is to enable the
estimation of single-molecule binding kinetics from particle motion alone.

**Data and references:** <https://zenodo.org/records/24957323>

**Contact:** Horacio Andrés Vargas Guzman (ICMAB), hguzman@icmab.es

---

Other parts of the board that matter for us (not transcribed): the **Teams** frame, where each
team duplicates an empty card with team name, challenge, members (with e-mail) and GitHub
repository; sections *1. Data Analysis & Reconstruction* and *3. Active Experiment* hold the other
challenges.
