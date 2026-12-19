# New_folder_3: 300 sim cases with the timing fix (17 Dec 2026)

Same case plans as New_folder_1 (`syn03/`, 100 cases) and New_folder_2 (`syn04/`, 200 cases), made with
`gen/make_series_v2.py`, which waits one 2 s interval after a fresh area before frame 0. With it the built-in
protein contrast/astigmatism jump falls at frame pair 2->3, as in the real data (was 3->4).
syn04: `python gen/make_balanced.py New_folder_3/syn04 200 2026 syn04`. syn03: `python gen/make_from_truth.py New_folder_1 New_folder_3/syn03`.
Stage moves, drift, artifact sizes and noise are new random draws. Results: overnight/sim_timing_fix.md.
Keep labels.csv / dev_labels.csv / truth_details.csv out of anything a method reads.
