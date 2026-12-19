# Acceptance rule, written 17 Dec 2026 07:03, before any change was made or run
Versions: A = e/new (frozen), B = h/new (raster_count measures the image axes; the other four files identical).
Both frozen (sha256) before the test, run once, interleaved seed by seed on one simulator; which version goes first alternates by seed.
1. raster_count on unseen seeds 701-710 (gold 8 nm) and 711-714 (711 gold 20 nm, 712 FeOx, 713 powder, 714 gold 8 nm twice as dense on continuous carbon): B must pass at least as many of the 14 as A.
2. All five skills on seeds 701-705: B's score must not be more than 0.01 below A's.
raster_count runs on 701-705 count for both parts. Specimen 714: e/new has not been run on it before; only the original skill had (4/4), so "passed before" holds for gold 20 nm, FeOx and powder only.
If B fails either part, A stays the submission and only its docstring is corrected. Development seeds: 301-324 only.

Added 17 Dec 07:45, still before any run on 701-714: the simulator builds up a hidden stage offset over a long session (up to 3.6 um after about 60 development runs; about 0.2 um after a fresh start), so the test starts on a freshly started simulator. Order: the five tasks on 701-705, then raster_count on 706-714. Pass/fail and score come from judge.py.
