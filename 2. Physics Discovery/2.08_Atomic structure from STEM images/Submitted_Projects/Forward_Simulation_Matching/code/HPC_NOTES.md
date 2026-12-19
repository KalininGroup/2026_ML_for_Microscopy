# Optional: wider search and a selector trained on all train images (did not improve the result)
`launch.py N` runs held-out fits on all train images (150 templates, 120 fits each) plus the wide fits on the test images, using N processes
(about 11 core-hours in total; 3 hours with 12 processes on a desktop CPU). Set STEM_DATA first.
Then `python3 sel_trainall.py 'wide_trainall_*.pkl' 'wide_test_*.pkl' [--final]` trains a selector on those fits, compares it with the submitted
selector on the same held-out train images, and with --final writes test_preds_wide.pkl.
Result (Dec 17): 55.7% under 0.1 A for the new selector vs 55.6% for the submitted one on the same 664 held-out images, so it was not adopted.
